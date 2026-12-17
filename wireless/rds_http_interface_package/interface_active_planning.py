"""Bind the wireless planner and trace context to the shared active protocol."""
from fastapi import APIRouter, Request
from active_request import handle_active_request
from planning.active import ActiveJobs
from planning.scope import changed_routes
from wireless.main import MODE, NODE_STAY_TIME
from . import interface_logging, interface_result_callback, rms_conversion_layer
from .rms_conversion_layer import (
    validate_active_data, to_internal_active, build_results_from_context, RMSInputError,
)

service = ActiveJobs(MODE, NODE_STAY_TIME, rms_conversion_layer, interface_result_callback, interface_logging)
router = APIRouter()
configure_plan_runner = service.configure_plan_runner
configure_context_ready_hook = service.configure_context_ready_hook
configure_no_path_hook = service.configure_no_path_hook
accept_active_request = service.accept
get_job = service.get_job
job_status = service.job_status
path_planning_ack = service.ack
_EXECUTOR = service.executor
_JOBS = service.jobs


def _selected_robot_ids(internal, context):
    if context.get("final_conflicts"):
        return [t["rms_robot_name"] for t in internal.tasks_data]
    return changed_routes(internal, context["timeline_engine"])


@router.post("/pathPlanningTask")
async def path_planning_task(request: Request):
    return await handle_active_request(request, lambda data: (validate_active_data, accept_active_request))


router.post("/pathPlanning/ack", status_code=200)(path_planning_ack)
router.get("/_integration/jobs/{task_id}")(job_status)
