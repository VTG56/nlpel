from abc import ABC, abstractmethod
from typing import List
from app.schemas import DetectedSpan

class RewriteProvider(ABC):
    @abstractmethod
    async def rewrite(self, text: str, detections: List[DetectedSpan]) -> str:
        """Generate neutral rewrite."""
        pass

    @property
    @abstractmethod
    def provider_name(self) -> str:
        pass
