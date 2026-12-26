"""Temporal history contains opaque identifiers and completion flags only."""

from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy


@workflow.defn
class FineTune:
    @workflow.run
    async def run(self, job_id: str):
        for _ in range(500):
            done = await workflow.execute_activity(
                "sft.advance",
                job_id,
                result_type=bool,
                start_to_close_timeout=timedelta(minutes=10),
                retry_policy=RetryPolicy(
                    initial_interval=timedelta(seconds=2), maximum_interval=timedelta(minutes=1)
                ),
            )
            if done:
                return
            await workflow.sleep(5)
        workflow.continue_as_new(job_id)
