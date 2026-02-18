from typing import List, Optional, Union, Any
from pydantic import BaseModel, Field, ConfigDict, field_validator

class DivisionDetection(BaseModel):
    division: str

class DepartmentDetection(BaseModel):
    department: Optional[str] = None

class FashionAttributeResponse(BaseModel):
    division: Optional[str] = ""
    department: Optional[str] = ""
    item_count: Optional[int] = 0
    is_garment_visible: Optional[bool] = True
    quality_issue: Optional[str] = None
    color: Optional[str] = ""
    pattern: Optional[str] = ""
    sleeve_length: Optional[str] = ""
    neckline: Optional[str] = ""
    fit: Optional[str] = ""
    gender: Optional[str] = ""
    garment_length: Optional[str] = ""
    material_type: Optional[str] = ""
    texture: Optional[str] = ""
    closure_type: Optional[str] = ""
    collar_type: Optional[str] = ""
    pocket_type: Optional[str] = ""
    style: Optional[List[str]] = []
    occasion: Optional[List[str]] = []
    season: Optional[List[str]] = []

    model_config = ConfigDict(extra="ignore")

    @field_validator("style", "occasion", "season", mode="before")
    @classmethod
    def ensure_list(cls, v: Any) -> List[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return [v]
        if isinstance(v, list):
            return [str(item) for item in v]
        return []

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
