from abc import ABC, abstractmethod
from typing import List
from app.schemas import DetectedSpan

class DetectionProvider(ABC):
    @abstractmethod
    def detect(self, text: str) -> List[DetectedSpan]:
        """Detect manipulative spans in text."""
        pass

    @property
    @abstractmethod
    def model_version(self) -> str:
        pass

    @property
    @abstractmethod
    def is_mock(self) -> bool:
        pass
