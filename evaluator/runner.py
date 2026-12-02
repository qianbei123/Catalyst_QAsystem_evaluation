from __future__ import annotations

import asyncio
import getpass
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Protocol

from .answer import Answerer, AnswerRequest
from .dataset import Sample
from .evaluation import Evaluation, EvaluationSpec, Failure, PhaseState, Record
from .judge import Judge, JudgeRequest

logger = logging.getLogger(__name__)


def _now_local() -> str:
    return datetime.now().astimezone().isoformat()


def _new_run_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"


def _current_user() -> str:
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001
        return ""


class Store(Protocol):
    def read(self, run_id: str) -> Evaluation | None: ...

    def write(self, evaluation: Evaluation) -> None: ...


class JsonStore:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    def _path(self, run_id: str) -> Path:
        if Path(run_id).name != run_id:
            raise ValueError(f"run_id must not contain path separators: {run_id!r}")
        return self.directory / f"{run_id}.json"

    def read(self, run_id: str) -> Evaluation | None:
        path = self._path(run_id)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            logger.warning("result file %s is not valid JSON; treating as missing: %s", path, error)
            return None
        if not isinstance(payload, dict):
            logger.warning("result file %s is not a JSON object; treating as missing", path)
            return None
        return Evaluation.from_dict(payload)

    def write(self, evaluation: Evaluation) -> None:
        path = self._path(evaluation.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(evaluation.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        _replace(temporary, path)


class JsonlStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def read(self, run_id: str) -> Evaluation | None:
        if not self.path.exists():
            return None
        lines = [
            line
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not lines:
            return None
        try:
            metadata = json.loads(lines[0])
        except json.JSONDecodeError as error:
            logger.warning("result file %s first line is not valid JSON: %s", self.path, error)
            return None
        if metadata.get("type") != "metadata":
            logger.warning("result file %s is missing a metadata line", self.path)
            return None
        try:
            results = [json.loads(line) for line in lines[1:]]
        except json.JSONDecodeError as error:
            logger.warning("result file %s has an invalid record line: %s", self.path, error)
            return None
        metadata.pop("type", None)
        return Evaluation.from_dict({**metadata, "results": results})

    def write(self, evaluation: Evaluation) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = evaluation.to_dict()
        results = payload.pop("results")
        lines = [json.dumps({"type": "metadata", **payload}, ensure_ascii=False)]
        lines.extend(json.dumps(record, ensure_ascii=False) for record in results)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        _replace(temporary, self.path)


def _replace(temporary: Path, path: Path) -> None:
    # Replacing while another process reads the file may be briefly refused; keep the snapshot and retry.
    for attempt in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * 2**attempt)


class Runner:
    def __init__(
        self,
        store: Store,
        *,
        max_concurrency: int = 8,
        progress: Callable[[str, int, int], None] | None = None,
    ):
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        self.store = store
        self.max_concurrency = max_concurrency
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self.progress = progress

    def begin(
        self,
        spec: EvaluationSpec,
        *,
        run_id: str | None = None,
        owner: str | None = None,
        resume: bool = True,
    ) -> Evaluation:
        if run_id is not None and resume:
            existing = self.store.read(run_id)
            if existing is not None:
                if existing.spec != spec:
                    logger.warning(
                        "run %s has an existing definition that differs from the given spec; keeping the existing one", run_id
                    )
                return existing
        return Evaluation(
            id=run_id or _new_run_id(),
            spec=spec,
            owner=_current_user() if owner is None else owner,
            created_at=_now_local(),
        )

    def _records_for(
        self, evaluation: Evaluation, samples: Iterable[Sample]
    ) -> tuple[dict[int | str, Record], list[Record]]:
        done = {
            record.id: record
            for record in evaluation.records
            if record.answer is not None
            and not (record.failure and record.failure.stage == "answer")
        }
        records = [
            done.get(sample.id)
            or Record(
                id=sample.id,
                question=sample.question,
                ground_truth=sample.ground_truth,
                context=sample.context,
            )
            for sample in samples
        ]
        evaluation.records = records
        return done, records

    async def generate(
        self,
        evaluation: Evaluation,
        samples: Iterable[Sample],
        answerer: Answerer,
        *,
        force: bool = False,
    ) -> Evaluation:
        if force:
            for record in evaluation.records:
                record.answer = None
                if record.failure and record.failure.stage == "answer":
                    record.failure = None
        done, records = self._records_for(evaluation, samples)
        pending = [record for record in records if record.id not in done]
        logger.info(
            "run %s generation: %d done, %d pending",
            evaluation.id,
            len(records) - len(pending),
            len(pending),
        )
        await self._run_phase(
            evaluation,
            evaluation.generation,
            pending,
            len(records),
            lambda record: self._answer(record, answerer),
            stage="answer",
            label="generation",
        )
        return evaluation

    async def judge(
        self,
        evaluation: Evaluation,
        judge: Judge,
        *,
        resume: bool = True,
        force: bool = False,
    ) -> Evaluation:
        if force:
            for record in evaluation.records:
                record.verdict = None
                if record.failure and record.failure.stage == "judge":
                    record.failure = None
        pending = [
            record
            for record in evaluation.records
            if record.answer is not None
            and not (
                resume
                and record.verdict is not None
                and not (record.failure and record.failure.stage == "judge")
            )
        ]
        logger.info(
            "run %s scoring: %d done, %d pending",
            evaluation.id,
            len(evaluation.records) - len(pending),
            len(pending),
        )
        if evaluation.scoring is None:
            evaluation.scoring = PhaseState()
        await self._run_phase(
            evaluation,
            evaluation.scoring,
            pending,
            sum(record.answer is not None for record in evaluation.records),
            lambda record: self._score(record, judge),
            stage="judge",
            label="scoring",
        )
        return evaluation

    async def pipeline(
        self,
        evaluation: Evaluation,
        samples: Iterable[Sample],
        answerer: Answerer,
        judge: Judge,
        *,
        force: bool = False,
    ) -> Evaluation:
        if force:
            for record in evaluation.records:
                record.answer = None
                record.verdict = None
                if record.failure and record.failure.stage in ("answer", "judge"):
                    record.failure = None
        done, records = self._records_for(evaluation, samples)
        answer_pending = [record for record in records if record.id not in done]
        judge_pending = [
            record
            for record in records
            if record.answer is not None
            and not (
                record.verdict is not None
                and not (record.failure and record.failure.stage == "judge")
            )
        ]
        total = len(records)
        answer_completed = total - len(answer_pending)
        judge_total = total
        judge_completed = sum(
            1
            for record in records
            if record.verdict is not None
            and not (record.failure and record.failure.stage == "judge")
        )

        if evaluation.generation.started_at is None:
            evaluation.generation.started_at = _now_local()
        evaluation.generation.finished_at = None
        if evaluation.scoring is None:
            evaluation.scoring = PhaseState()
        if evaluation.scoring.started_at is None:
            evaluation.scoring.started_at = _now_local()
        evaluation.scoring.finished_at = None
        evaluation.status = "partial"
        await asyncio.to_thread(self.store.write, evaluation)

        if self.progress is not None:
            self.progress("answer", answer_completed, total)
            self.progress("judge", judge_completed, judge_total)

        answer_queue: asyncio.Queue[Record | None] = asyncio.Queue()
        judge_queue: asyncio.Queue[Record | None] = asyncio.Queue()
        for record in answer_pending:
            answer_queue.put_nowait(record)
        for _ in range(self.max_concurrency):
            answer_queue.put_nowait(None)
        for record in judge_pending:
            judge_queue.put_nowait(record)

        write_lock = asyncio.Lock()

        async def persist() -> None:
            async with write_lock:
                await asyncio.to_thread(self.store.write, evaluation)

        async def answer_worker() -> None:
            nonlocal answer_completed, judge_total
            while (record := await answer_queue.get()) is not None:
                try:
                    await self._answer(record, answerer)
                    if record.failure and record.failure.stage == "answer":
                        record.failure = None
                except Exception as exc:  # noqa: BLE001 - record a single failure, do not abort the batch
                    record.failure = Failure(stage="answer", message=str(exc))
                    logger.error("sample %s generation failed: %s", record.id, exc)
                    judge_total -= 1
                else:
                    if record.answer is not None:
                        judge_queue.put_nowait(record)
                await persist()
                answer_completed += 1
                if self.progress is not None:
                    self.progress("answer", answer_completed, total)
                    if judge_total != total:
                        self.progress("judge", judge_completed, judge_total)

        async def judge_worker() -> None:
            nonlocal judge_completed
            while (record := await judge_queue.get()) is not None:
                try:
                    await self._score(record, judge)
                    if record.failure and record.failure.stage == "judge":
                        record.failure = None
                except Exception as exc:  # noqa: BLE001 - record a single failure, do not abort the batch
                    record.failure = Failure(stage="judge", message=str(exc))
                    logger.error("sample %s scoring failed: %s", record.id, exc)
                await persist()
                judge_completed += 1
                if self.progress is not None:
                    self.progress("judge", judge_completed, judge_total)

        answer_workers = [
            asyncio.create_task(answer_worker()) for _ in range(self.max_concurrency)
        ]
        judge_workers = [
            asyncio.create_task(judge_worker()) for _ in range(self.max_concurrency)
        ]

        await asyncio.gather(*answer_workers)
        evaluation.generation.finished_at = _now_local()
        await persist()
        for _ in range(self.max_concurrency):
            judge_queue.put_nowait(None)
        await asyncio.gather(*judge_workers)
        evaluation.scoring.finished_at = _now_local()
        evaluation.status = "complete"
        await persist()
        return evaluation

    async def run(
        self,
        spec: EvaluationSpec,
        samples: Iterable[Sample],
        answerer: Answerer,
        judge: Judge | None = None,
        *,
        run_id: str | None = None,
        owner: str | None = None,
        resume: bool = True,
        force: bool = False,
    ) -> Evaluation:
        evaluation = self.begin(spec, run_id=run_id, owner=owner, resume=resume)
        await self.generate(evaluation, samples, answerer, force=force)
        if judge is not None:
            await self.judge(evaluation, judge, resume=resume, force=force)
        return evaluation

    async def _answer(self, record: Record, answerer: Answerer) -> None:
        record.answer = await answerer.answer(
            AnswerRequest(record.id, record.question, deepcopy(record.context))
        )

    async def _score(self, record: Record, judge: Judge) -> None:
        assert record.answer is not None
        record.verdict = await judge.judge(
            JudgeRequest(
                record.id,
                record.question,
                record.ground_truth,
                record.answer.text,
                deepcopy(record.context),
            )
        )

    async def _run_phase(
        self,
        evaluation: Evaluation,
        phase: PhaseState,
        pending: list[Record],
        total: int,
        action: Callable[[Record], Awaitable[None]],
        *,
        stage: str,
        label: str,
    ) -> None:
        if phase.started_at is None:
            phase.started_at = _now_local()
        phase.finished_at = None
        evaluation.status = "partial"
        await asyncio.to_thread(self.store.write, evaluation)

        write_lock = asyncio.Lock()
        completed = total - len(pending)
        if self.progress is not None:
            self.progress(stage, completed, total)

        async def process(record: Record) -> None:
            nonlocal completed
            try:
                async with self._semaphore:
                    await action(record)
                if record.failure and record.failure.stage == stage:
                    record.failure = None
            except Exception as exc:  # noqa: BLE001 - record a single failure, do not abort the batch
                record.failure = Failure(stage=stage, message=str(exc))
                logger.error("sample %s %s failed: %s", record.id, label, exc)
            async with write_lock:
                await asyncio.to_thread(self.store.write, evaluation)
            completed += 1
            if self.progress is not None:
                self.progress(stage, completed, total)

        await asyncio.gather(*(process(record) for record in pending))
        phase.finished_at = _now_local()
        evaluation.status = "complete"
        await asyncio.to_thread(self.store.write, evaluation)
