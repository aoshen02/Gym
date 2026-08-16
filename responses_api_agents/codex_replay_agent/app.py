# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Replay a recorded agent trajectory turn by turn against the policy model.

One dataset row is one recorded session. Each turn issues a real request
carrying the full conversation so far, then discards the model's own output
and appends the *recorded* assistant and user messages instead. Keeping the
recording on the wire is what makes every routing policy see a byte-identical
request sequence; feeding the model's own output back would make the context
diverge per run and drown the comparison in sampling noise.

No tools are executed: the recorded user messages already contain the tool
output captured when the trajectory was produced.
"""

import json
from typing import Any, Dict, List

from fastapi import Request, Response
from pydantic import ConfigDict, ValidationError

from nemo_gym.base_resources_server import (
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
)
from nemo_gym.base_responses_api_agent import (
    BaseResponsesAPIAgentConfig,
    Body,
    SimpleResponsesAPIAgent,
)
from nemo_gym.config_types import ModelServerRef
from nemo_gym.openai_utils import (
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.server_utils import get_response_json, raise_for_status


class CodexReplayAgentConfig(BaseResponsesAPIAgentConfig):
    model_server: ModelServerRef
    max_turns: int = 100


class CodexReplayAgentRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")

    replay_turns: List[Dict[str, str]]


class CodexReplayAgentVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")


class CodexReplayAgentVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    num_model_calls: int
    final_input_messages: int


class CodexReplayAgent(SimpleResponsesAPIAgent):
    config: CodexReplayAgentConfig

    async def responses(
        self,
        request: Request,
        response: Response,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        body = body.model_copy(deep=True)

        if isinstance(body.input, str):
            body.input = [NeMoGymEasyInputMessage(role="user", content=body.input)]

        model_response = await self.server_client.post(
            server_name=self.config.model_server.name,
            url_path=self.url_path_for_request("/v1/responses", request),
            json=body,
            cookies=request.cookies,
        )
        await raise_for_status(model_response)
        model_response_json = await get_response_json(model_response)

        try:
            parsed_response = NeMoGymResponse.model_validate(model_response_json)
        except ValidationError as e:
            raise RuntimeError(
                f"Received an invalid response from model server: {json.dumps(model_response_json)}"
            ) from e

        for k, v in (*request.cookies.items(), *model_response.cookies.items()):
            response.set_cookie(k, v)

        return parsed_response

    async def run(
        self,
        request: Request,
        body: CodexReplayAgentRunRequest,
    ) -> CodexReplayAgentVerifyResponse:
        cookies = request.cookies
        params: Dict[str, Any] = json.loads(
            body.responses_create_params.model_dump_json(exclude_none=True)
        )

        messages = params["input"]
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        last_response_json: Dict[str, Any] = {}
        num_calls = 0

        for turn in body.replay_turns[: self.config.max_turns]:
            model_response = await self.server_client.post(
                server_name=self.config.name,
                url_path=self.url_path_for_run("/v1/responses", body),
                json=params | {"input": messages},
                cookies=cookies,
            )
            await raise_for_status(model_response)
            cookies = cookies | {k: v.value for k, v in model_response.cookies.items()}
            last_response_json = await get_response_json(model_response)
            num_calls += 1

            messages = messages + [
                {"role": "assistant", "content": turn["assistant"]},
                {"role": "user", "content": turn["user"]},
            ]

        return CodexReplayAgentVerifyResponse.model_validate(
            body.model_dump()
            | {
                "response": last_response_json,
                "reward": 0.0,
                "num_model_calls": num_calls,
                "final_input_messages": len(messages),
            }
        )


if __name__ == "__main__":
    CodexReplayAgent.run_webserver()
