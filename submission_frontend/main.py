import os
import re
import json
from typing import Any, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import vertexai
from google.adk.sessions.vertex_ai_session_service import VertexAiSessionService

# Initialize FastAPI app
app = FastAPI(title="Manager Compliance Dashboard")

# Set up templates directory relative to main.py
current_dir = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(current_dir, "templates"))

# Parse connection configuration from AGENT_RUNTIME_ID
agent_runtime_id = os.environ.get("AGENT_RUNTIME_ID", "")
project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
location = "us-east1"
agent_engine_id = ""

if agent_runtime_id:
    # E.g. projects/327786330168/locations/us-east1/reasoningEngines/9100473025148485632
    parts = agent_runtime_id.split("/")
    if len(parts) >= 6:
        if not project_id:
            project_id = parts[1]
        location = parts[3]
        agent_engine_id = parts[5]

# Fallback: check deployment_metadata.json in workspace
if not project_id or not agent_engine_id:
    try:
        # Check parent folder for deployment_metadata.json
        meta_path = os.path.join(current_dir, "../expense-agent/deployment_metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
                runtime_id = meta.get("remote_agent_runtime_id", "")
                parts = runtime_id.split("/")
                if len(parts) >= 6:
                    if not project_id:
                        project_id = parts[1]
                    location = parts[3]
                    agent_engine_id = parts[5]
                    agent_runtime_id = runtime_id
    except Exception:
        pass

# Initialize session service
session_service = VertexAiSessionService(
    project=project_id,
    location=location,
    agent_engine_id=agent_engine_id
)

class ActionPayload(BaseModel):
    action: str  # "approve" or "reject"
    interrupt_id: str

@app.get("/", response_class=HTMLResponse)
async def get_dashboard(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/api/pending")
async def get_pending():
    try:
        # 1. List all sessions
        list_resp = await session_service.list_sessions(app_name="app")
        pending = []
        
        # 2. Iterate and fetch full history for each session
        for s in list_resp.sessions:
            session = await session_service.get_session(
                app_name="app",
                user_id=s.user_id,
                session_id=s.id
            )
            if not session or not session.events:
                continue
                
            # 3. Identify unresolved adk_request_input function calls
            pending_calls = {}  # interrupt_id -> function_call_args
            for event in session.events:
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        if part.function_call and part.function_call.name == "adk_request_input":
                            fc = part.function_call
                            pending_calls[fc.id] = fc.args or {}
                        elif part.function_response and part.function_response.name == "adk_request_input":
                            fr = part.function_response
                            pending_calls.pop(fr.id, None)
            
            # Find compliance reviewer decision explanation if available
            compliance_review = None
            for event in session.events:
                if event.author == "llm_reviewer" and event.content:
                    for part in event.content.parts:
                        if part.text:
                            try:
                                review_data = json.loads(part.text)
                                compliance_review = {
                                    "decision": review_data.get("decision"),
                                    "reason": review_data.get("reason")
                                }
                            except Exception:
                                compliance_review = {
                                    "decision": "unknown",
                                    "reason": part.text
                                }
            
            # Retrieve expense details from session state
            expense = session.state.get("expense", {})
            
            # Fallback check: if no formal adk_request_input interrupt is found,
            # but the session has finished with status "pending_human_review",
            # we want to still display it on the dashboard.
            # We construct a virtual interrupt_id.
            if not pending_calls:
                # Check last event output status
                last_event = session.events[-1] if session.events else None
                last_output = last_event.output if last_event else None
                if (last_output and last_output.get("status") == "pending_human_review") or \
                   (session.state and session.state.get("expense", {}).get("status") == "pending_human_review"):
                    pending_calls["virtual-interrupt"] = {}
            
            if pending_calls:
                for interrupt_id, args in pending_calls.items():
                    pending.append({
                        "session_id": session.id,
                        "user_id": session.user_id,
                        "interrupt_id": interrupt_id,
                        "expense": expense,
                        "compliance_review": compliance_review,
                        "args": args
                    })
        return pending
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/action/{session_id}")
async def post_action(session_id: str, payload: ActionPayload):
    approved = (payload.action == "approve")
    
    # Formulate resume payload dict
    if payload.interrupt_id == "virtual-interrupt":
        # Fallback for finished sessions: send user JSON message
        resume_message = {
            "role": "user",
            "parts": [
                {
                    "text": json.dumps({
                        "decision": payload.action,
                        "reason": "Cleared by manager via dashboard"
                    })
                }
            ]
        }
    else:
        # Standard resume payload for real interrupts
        resume_message = {
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "id": payload.interrupt_id,
                        "name": "adk_request_input",
                        "response": {"approved": approved}
                    }
                }
            ]
        }

    
    try:
        # Initialize Vertex AI Client
        client = vertexai.Client(location=location, project=project_id)
        agent = client.agent_engines.get(name=agent_runtime_id)
        
        # Consume the stream to resume the paused session on Agent Runtime
        async for chunk in agent.api_client._async_stream_query(
            name=agent.api_resource.name,
            config={
                "class_method": "async_stream_query",
                "input": {
                    "user_id": "default-user",
                    "session_id": session_id,
                    "message": resume_message
                },
                "include_all_fields": True
            }
        ):
            pass  # We consume all chunks of the stream to wait for completion
            
        return {"status": "success", "detail": "Session resumed successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
