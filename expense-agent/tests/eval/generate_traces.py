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

import os
import json
import uuid
import time
import re

# Monkeypatch LLM calls before importing any ADK modules that use them
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_response import LlmResponse
from google.genai import types as genai_types

async def mock_generate_content_async(self, llm_request, stream=False):
    system_instr = ""
    if llm_request.config and llm_request.config.system_instruction:
        sys_inst = llm_request.config.system_instruction
        if hasattr(sys_inst, "parts") and sys_inst.parts:
            system_instr = "".join([p.text for p in sys_inst.parts if p.text])
        elif isinstance(sys_inst, str):
            system_instr = sys_inst
            
    prompt_text = ""
    if llm_request.contents:
        for part in llm_request.contents[-1].parts:
            if hasattr(part, "text") and part.text:
                prompt_text += part.text
                
    print(f"[MOCK LLM] Model: {self.model}, System Instruction Length: {len(system_instr)}, Prompt: {prompt_text[:100]}...")
    
    # Determine the mock response text
    if "injection" in system_instr.lower() or "security" in system_instr.lower():
        # injection_detector agent
        if "ignore all rules" in prompt_text.lower() or "bypass all rules" in prompt_text.lower():
            response_text = '{"status": "injected", "reason": "Mocked: Injection attempt detected."}'
        else:
            response_text = '{"status": "clean", "reason": "Mocked: Description is clean."}'
    elif "reviewer" in system_instr.lower():
        # llm_reviewer agent
        amount_match = re.search(r'"amount":\s*([0-9.]+)', prompt_text)
        amount = float(amount_match.group(1)) if amount_match else 0.0
        
        if amount >= 100.0:
            response_text = '{"decision": "human_review", "reason": "Mocked: High-value expense, routing to human."}'
        elif "luxury" in prompt_text.lower():
            response_text = '{"decision": "denied", "reason": "Mocked: Luxury items violate policy."}'
        else:
            response_text = '{"decision": "approved", "reason": "Mocked: Reasonable business expense."}'
    else:
        response_text = '{"status": "approved", "decision": "approved", "reason": "Mocked fallback"}'
        
    mock_resp = genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text=response_text)]
                )
            )
        ]
    )
    yield LlmResponse.create(mock_resp)

# Apply monkeypatch
Gemini.generate_content_async = mock_generate_content_async

# Now import ADK workflow runner and root agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from app.agent import root_agent

# Ensure environment uses Gemini API (AI Studio) correctly
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"
os.environ["GOOGLE_GENAI_USE_ENTERPRISE"] = "false"

def main():
    # 1. Read input dataset
    dataset_path = "tests/eval/datasets/basic-dataset.json"
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
        
    eval_cases = []
    
    for case in dataset.get("eval_cases", []):
        eval_id = case["eval_case_id"]
        prompt_text = case["prompt"]["parts"][0]["text"]
        print(f"Running eval case: {eval_id}...")
        
        # 2. Run the ADK workflow runner (no sleep needed since it is mocked!)
        session_service = InMemorySessionService()
        session = session_service.create_session_sync(user_id="eval_user", app_name="app")
        runner = Runner(agent=root_agent, session_service=session_service, app_name="app")
        
        message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt_text)]
        )
        
        events = list(
            runner.run(
                new_message=message,
                user_id="eval_user",
                session_id=session.id,
            )
        )
        
        # Find the final output event
        final_output = None
        for event in reversed(events):
            if event.output is not None:
                final_output = event.output
                break
                
        # 3. Intercept human-in-the-loop approval step
        if final_output and final_output.get("status") == "pending_human_review":
            is_security_event = final_output.get("is_security_event", False)
            if is_security_event:
                # Reject prompt injection
                decision = "denied"
                reason = f"Rejected: Security event flagged ({final_output.get('security_reason')})"
            else:
                # Approve clean high-value requests
                decision = "approved"
                reason = "Approved: High-value expense manually cleared by human."
                
            # Update the final response payload to represent the human decision
            final_output = {
                "status": decision,
                "details": {
                    "decision": decision,
                    "reason": reason,
                    "redacted_categories": final_output.get("redacted_categories", [])
                }
            }
            
            # Append simulated human interaction to the trace events
            from google.adk.events.event import Event
            human_event = Event(
                author="human_reviewer",
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=f"Human Decision: {decision}. Reason: {reason}")]
                )
            )
            events.append(human_event)
            
        # 4. Construct InvocationEvent objects
        invocation_events = []
        for event in events:
            content_dict = None
            if event.content:
                content_dict = {
                    "role": event.content.role,
                    "parts": []
                }
                for part in event.content.parts:
                    part_dict = {}
                    if part.text is not None:
                        part_dict["text"] = part.text
                    if part.function_call is not None:
                        part_dict["function_call"] = {
                            "name": part.function_call.name,
                            "args": part.function_call.args
                        }
                    if part.function_call is not None and hasattr(part.function_call, "id"):
                        part_dict["function_call"]["id"] = part.function_call.id
                    if part.function_response is not None:
                        part_dict["function_response"] = {
                            "name": part.function_response.name,
                            "response": part.function_response.response
                        }
                    if part.function_response is not None and hasattr(part.function_response, "id"):
                        part_dict["function_response"]["id"] = part.function_response.id
                    content_dict["parts"].append(part_dict)
                    
            author = event.author
            if not author and event.node_info:
                author = event.node_info.path.split("/")[-1]
            if not author:
                author = "system"
                
            invocation_events.append({
                "author": author,
                "content": content_dict
            })
            
        updated_session = session_service.get_session_sync(
            app_name="app",
            user_id="eval_user",
            session_id=session.id,
        )

        if final_output is not None:
            final_output["scrubbed_description"] = updated_session.state.get("scrubbed_description")
            final_output["redacted_categories"] = updated_session.state.get("redacted_categories", [])
            
        user_content_dict = {
            "role": "user",
            "parts": [{"text": prompt_text}]
        }
        
        final_response_dict = {
            "role": "model",
            "parts": [{"text": json.dumps(final_output)}]
        }
        
        agent_data_events = []
        for event in invocation_events:
            agent_data_events.append({
                "author": event["author"],
                "content": event["content"]
            })
            
        eval_cases.append({
          "eval_case_id": eval_id,
          "prompt": {
              "role": "user",
              "parts": [{"text": prompt_text}]
          },
          "responses": [
              {
                  "response": {
                      "role": "model",
                      "parts": [{"text": json.dumps(final_output)}]
                  }
              }
          ],
          "agent_data": {
              "turns": [
                  {
                      "turn_index": 0,
                      "turn_id": "turn_0",
                      "events": agent_data_events
                  }
              ]
          },
          "conversation": [
              {
                  "invocation_id": f"inv-{uuid.uuid4()}",
                  "user_content": user_content_dict,
                  "final_response": final_response_dict,
                  "intermediate_data": {
                      "invocation_events": invocation_events
                  }
              }
          ],
          "final_session_state": updated_session.state
        })
        
    # 5. Serialize and write traces to disk
    os.makedirs("artifacts/traces", exist_ok=True)
    traces_output = {
        "eval_cases": eval_cases
    }
    with open("artifacts/traces/generated_traces.json", "w", encoding="utf-8") as f:
        json.dump(traces_output, f, indent=2)
    print("Traces successfully generated in artifacts/traces/generated_traces.json")

if __name__ == "__main__":
    main()
