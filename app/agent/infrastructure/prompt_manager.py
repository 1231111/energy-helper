"""提示词管理器。"""

from __future__ import annotations

import logging

from app.agent.domain.prompt import PromptTemplate, REACT_PROMPT, DIRECT_PROMPT

logger = logging.getLogger(__name__)


class PromptManager:
    """提示词管理器。"""

    def __init__(self):
        self._templates: dict[str, PromptTemplate] = {
            "react": REACT_PROMPT,
            "direct": DIRECT_PROMPT,
        }

    def register(self, template: PromptTemplate):
        self._templates[template.name] = template

    def get(self, name: str) -> PromptTemplate:
        return self._templates.get(name, DIRECT_PROMPT)

    def render(self, name: str, **kwargs) -> tuple[str, str]:
        """渲染模板，返回 (system, user)。"""
        template = self.get(name)
        return template.render_system(**kwargs), template.render_user(**kwargs)


prompt_manager = PromptManager()
