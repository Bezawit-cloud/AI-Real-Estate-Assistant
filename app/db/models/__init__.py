"""Importing this package registers all models on ``Base.metadata``."""

from app.db.models.area import Area, AreaAlias
from app.db.models.base import Base
from app.db.models.property import Property

__all__ = ["Area", "AreaAlias", "Base", "Property"]
