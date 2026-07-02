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
from typing import Any, Literal
from pydantic import BaseModel, Field

import google.auth
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.workflow import Workflow, START
from google.adk.events.event import Event
from google.genai import types

# Set up project details from environment if available
try:
    _, project_id = google.auth.default()
except Exception:
    project_id = None

os.environ["GOOGLE_CLOUD_PROJECT"] = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"

# Define classification output schema
class Classification(BaseModel):
    category: Literal["shipping", "unrelated"] = Field(
        description="Category of the query. 'shipping' if related to shipping (rates, tracking, delivery, returns). 'unrelated' otherwise."
    )

# 1. Classification Agent
classifier_agent = LlmAgent(
    name="classifier_agent",
    model=Gemini(
        model="gemini-2.5-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are a routing assistant. Classify the user query into one of two categories:\n"
        "1. 'shipping': If the user query is about shipping rates, tracking, delivery, returns, or shipping FAQs.\n"
        "2. 'unrelated': If the query is about anything else unrelated to shipping.\n"
        "Provide your answer matching the required output schema."
    ),
    output_schema=Classification,
)

# 2. Router node to inspect classification and return route
def router_node(node_input: dict) -> Event:
    category = node_input.get("category", "unrelated")
    return Event(output=None, route=category)

# 3. Shipping FAQ Agent
shipping_faq_agent = LlmAgent(
    name="shipping_faq_agent",
    model=Gemini(
        model="gemini-2.5-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are a helpful customer support representative for a shipping company.\n"
        "Answer the customer's shipping-related questions (rates, tracking, delivery, returns) politely and accurately."
    ),
)

# 4. Decline node for unrelated queries
def decline_node(node_input: Any = None):
    message = (
        "I'm sorry, but I can only assist with shipping-related queries "
        "(such as rates, tracking, delivery, and returns). "
        "How can I help you with your shipping needs today?"
    )
    yield Event(content=types.Content(role='model', parts=[types.Part.from_text(text=message)]))
    yield Event(output=message)

# 5. Define graph workflow edges with conditional routing map
edges = [
    (START, classifier_agent),
    (classifier_agent, router_node),
    (router_node, {
        "shipping": shipping_faq_agent,
        "unrelated": decline_node,
    }),
]

# 6. Instantiate Workflow
root_agent = Workflow(
    name="customer_support_workflow",
    edges=edges,
)

app = App(
    root_agent=root_agent,
    name="app",
)
