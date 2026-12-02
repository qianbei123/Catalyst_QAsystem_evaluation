from __future__ import annotations

from .. import JudgeRequest, Verdict


class ExactMatchJudge:
    async def judge(self, request: JudgeRequest) -> Verdict:
        match = str(request.response).strip() == str(request.ground_truth).strip()
        return Verdict(metrics={"exact_match": float(match)})


JUDGES: dict[str, type] = {
    "exact_match": ExactMatchJudge,
}
