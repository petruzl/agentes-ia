# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
import os
import base64
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import anyio

from google.adk.cli.fast_api import get_fast_api_app
from google.adk.runners import Runner
from google.genai import types

from app.app_utils import services
from app.app_utils.typing import Feedback

# Configure standard Python logging for console logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("expense-agent")

load_dotenv()

allow_origins = (
    os.getenv("ALLOW_ORIGINS", "").split(",") if os.getenv("ALLOW_ORIGINS") else None
)

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Define Pydantic models for Pub/Sub push subscription request
class PubSubMessage(BaseModel):
    attributes: dict[str, str] | None = None
    data: str
    messageId: str
    message_id: str | None = None
    publishTime: str | None = None
    publish_time: str | None = None


class PubSubPushRequest(BaseModel):
    message: PubSubMessage
    subscription: str


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    from app.agent import app as adk_app
    from app.agent import root_agent

    runner = Runner(
        app=adk_app,
        session_service=services.get_session_service(),
        artifact_service=services.get_artifact_service(),
        auto_create_session=True,
    )
    app.state.runner = runner
    app.state.root_agent = root_agent
    yield


app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=True,
    artifact_service_uri=services.ARTIFACT_SERVICE_URI,
    allow_origins=allow_origins,
    session_service_uri=services.SESSION_SERVICE_URI,
    otel_to_cloud=False,
    lifespan=lifespan,
)
app.title = "expense-agent"
app.description = "API for interacting with the Ambient Expense Agent"


@app.post("/pubsub")
@app.post("/")
async def handle_pubsub(request: PubSubPushRequest) -> dict[str, Any]:
    """Ambient endpoint that receives Pub/Sub push messages and runs the workflow."""
    logger.info(f"Received Pub/Sub message. Subscription path: {request.subscription}")
    
    # 1. Normalize subscription path to keep session records readable
    subscription_short_name = request.subscription.split("/")[-1]
    message_id = request.message.messageId or request.message.message_id or str(uuid.uuid4())
    
    # 2. Decode the base64 data payload
    try:
        decoded_bytes = base64.b64decode(request.message.data)
        decoded_str = decoded_bytes.decode("utf-8")
        logger.info(f"Decoded Pub/Sub payload: {decoded_str}")
    except Exception as e:
        logger.error(f"Failed to decode base64 payload: {str(e)}")
        raise HTTPException(status_code=400, detail="Invalid base64 encoding in message.data")
        
    # 3. Feed the payload into the workflow runner
    runner = app.state.runner
    
    message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=decoded_str)]
    )
    
    def execute_workflow() -> list[Any]:
        return list(
            runner.run(
                new_message=message,
                user_id=subscription_short_name,
                session_id=message_id,
            )
        )
        
    logger.info(f"Starting workflow execution for session: {message_id}")
    try:
        events = await anyio.to_thread.run_sync(execute_workflow)
    except Exception as e:
        logger.exception("Error executing workflow")
        raise HTTPException(status_code=500, detail=f"Workflow execution failed: {str(e)}")
        
    # 4. Extract and return the final output event
    final_output = None
    for event in reversed(events):
        if event.output is not None:
            final_output = event.output
            break
            
    logger.info(f"Workflow completed successfully. Final Output: {final_output}")
    return {"status": "success", "session_id": message_id, "output": final_output}


@app.post("/feedback")
def collect_feedback(feedback: Feedback) -> dict[str, str]:
    """Collect and log feedback."""
    logger.info(f"Feedback collected: {feedback.model_dump()}")
    return {"status": "success"}


# Main execution
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
