"""
Storage backends for persisting compressed content and summaries.
"""
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
import json
import os
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class BaseStorage(ABC):
    """Abstract base class for storage backends."""
    
    @abstractmethod
    async def store(self, key: str, value: Any) -> bool:
        """Store a value with the given key."""
        pass
    
    @abstractmethod
    async def retrieve(self, key: str) -> Optional[Any]:
        """Retrieve a value by key."""
        pass
    
    @abstractmethod
    async def delete(self, key: str) -> bool:
        """Delete a value by key."""
        pass
    
    @abstractmethod
    async def exists(self, key: str) -> bool:
        """Check if a key exists."""
        pass
    
    @abstractmethod
    async def list_keys(self, prefix: str = "") -> List[str]:
        """List all keys with optional prefix filter."""
        pass
    
    async def store_with_metadata(
        self,
        key: str,
        value: Any,
        metadata: Dict[str, Any] = None
    ) -> bool:
        """Store a value with associated metadata."""
        wrapped = {
            "value": value,
            "metadata": metadata or {},
            "stored_at": datetime.now().isoformat()
        }
        return await self.store(key, wrapped)
    
    async def retrieve_with_metadata(
        self,
        key: str
    ) -> Optional[tuple[Any, Dict[str, Any]]]:
        """Retrieve a value and its metadata."""
        wrapped = await self.retrieve(key)
        if wrapped and isinstance(wrapped, dict) and "value" in wrapped:
            return wrapped["value"], wrapped.get("metadata", {})
        return wrapped, {} if wrapped else (None, {})


class MemoryStorage(BaseStorage):
    """In-memory storage backend."""
    
    def __init__(self):
        self._store: Dict[str, Any] = {}
    
    async def store(self, key: str, value: Any) -> bool:
        self._store[key] = value
        return True
    
    async def retrieve(self, key: str) -> Optional[Any]:
        return self._store.get(key)
    
    async def delete(self, key: str) -> bool:
        if key in self._store:
            del self._store[key]
            return True
        return False
    
    async def exists(self, key: str) -> bool:
        return key in self._store
    
    async def list_keys(self, prefix: str = "") -> List[str]:
        return [k for k in self._store.keys() if k.startswith(prefix)]
    
    def clear(self):
        """Clear all stored data."""
        self._store.clear()


class FileStorage(BaseStorage):
    """File-based storage backend."""
    
    def __init__(self, base_path: str = ".context_storage"):
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)
    
    def _get_file_path(self, key: str) -> str:
        """Get file path for a key."""
        # Sanitize key for use as filename
        safe_key = key.replace("/", "_").replace("\\", "_")
        return os.path.join(self.base_path, f"{safe_key}.json")
    
    async def store(self, key: str, value: Any) -> bool:
        try:
            file_path = self._get_file_path(key)
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(value, f, ensure_ascii=False, indent=2, default=str)
            return True
        except Exception as e:
            logger.error(f"Failed to store {key}: {e}")
            return False
    
    async def retrieve(self, key: str) -> Optional[Any]:
        try:
            file_path = self._get_file_path(key)
            if not os.path.exists(file_path):
                return None
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to retrieve {key}: {e}")
            return None
    
    async def delete(self, key: str) -> bool:
        try:
            file_path = self._get_file_path(key)
            if os.path.exists(file_path):
                os.remove(file_path)
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to delete {key}: {e}")
            return False
    
    async def exists(self, key: str) -> bool:
        return os.path.exists(self._get_file_path(key))
    
    async def list_keys(self, prefix: str = "") -> List[str]:
        keys = []
        for filename in os.listdir(self.base_path):
            if filename.endswith(".json"):
                key = filename[:-5]  # Remove .json
                if key.startswith(prefix):
                    keys.append(key)
        return keys


class StorageFactory:
    """Factory for creating storage backends."""
    
    _backends: Dict[str, type] = {
        "memory": MemoryStorage,
        "file": FileStorage,
    }
    
    @classmethod
    def register(cls, name: str, backend_class: type):
        """Register a storage backend."""
        cls._backends[name] = backend_class
    
    @classmethod
    def create(cls, backend_type: str, **kwargs) -> BaseStorage:
        """Create a storage backend instance."""
        if backend_type not in cls._backends:
            raise ValueError(f"Unknown storage backend: {backend_type}")
        return cls._backends[backend_type](**kwargs)
    
    @classmethod
    def available_backends(cls) -> List[str]:
        """Get list of available backends."""
        return list(cls._backends.keys())
