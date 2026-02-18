import json
import logging
import re
from typing import Dict, Any, Optional, List
from groq import Groq
from tenacity import retry, stop_after_attempt, wait_fixed, retry_if_exception
from app.config import settings
from app.utils import encode_image
from app.schemas import FashionAttributeResponse, DivisionDetection, DepartmentDetection

logger = logging.getLogger(__name__)

def clean_json_response(content: str) -> str:
    """Removes markdown and extra text from LLM response."""
    # Remove markdown code blocks
    content = re.sub(r'```json\s*', '', content)
    content = re.sub(r'```\s*', '', content)
    return content.strip()

class GroqService:
    def __init__(self):
        self.client = Groq(api_key=settings.GROQ_API_KEY)
        self.model = settings.GROQ_MODEL

    @retry(stop=stop_after_attempt(settings.MAX_RETRIES), wait=wait_fixed(2))
    def _call_groq(self, system_prompt: str, user_content: List[Dict[str, Any]]) -> str:
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            temperature=0.1,
            max_tokens=1024,
            response_format={"type": "json_object"}
        )
        return clean_json_response(completion.choices[0].message.content)

    def detect_division(self, image_bytes: bytes, allowed_divisions: List[str]) -> str:
        """Stage 1: Detect Division"""
        system_prompt = f"You are a fashion expert. Return ONLY valid JSON with 'division' key. Allowed values: {', '.join(allowed_divisions)}"
        user_content = [
            {"type": "text", "text": "Detect the division for the garment in this image. Focus on the core category (Men, Women Western, etc.)."},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encode_image(image_bytes)}"}}
        ]
        
        raw_response = self._call_groq(system_prompt, user_content)
        data = json.loads(raw_response)
        div = str(data.get("division", "")).strip()
        
        # Case-insensitive matching
        for allowed in allowed_divisions:
            if div.lower() == allowed.lower():
                return allowed
        
        raise ValueError(f"Invalid division detected: '{div}'. Allowed: {allowed_divisions}")

    def detect_department(self, image_bytes: bytes, division: str, allowed_departments: List[str]) -> Optional[str]:
        """Stage 2: Detect Department based on Division"""
        if not allowed_departments:
            return None
            
        system_prompt = (
            f"You are a fashion expert. Detect the department for this '{division}' garment. "
            f"Return ONLY JSON with 'department' key. You must pick from the provided list."
        )
        user_content = [
            {"type": "text", "text": f"Select the most appropriate department from this list for the {division} garment: {', '.join(allowed_departments)}"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encode_image(image_bytes)}"}}
        ]
        
        raw_response = self._call_groq(system_prompt, user_content)
        data = json.loads(raw_response)
        dept = str(data.get("department", "")).strip()
        
        # Exact case match for department as per requirements
        if dept in allowed_departments:
            return dept
        
        # Fallback to case-insensitive if exact match fails
        for allowed in allowed_departments:
            if dept.lower() == allowed.lower():
                return allowed
                
        return None

    def extract_attributes(self, image_bytes: bytes, division: str, department: Optional[str]) -> Dict[str, Any]:
        """Stage 3: Extract remaining attributes with full context"""
        system_prompt = (
            "You are a professional fashion attribute extractor. Return ONLY valid JSON. "
            "If an attribute is not visible, set it to null. Use the specified allowed values strictly."
        )
        
        user_prompt = f"""
Division: {division}
Department: {department or 'N/A'}

Extract these attributes carefully:
- item_count (integer)
- is_garment_visible (boolean)
- quality_issue (null if visible)
- color: [black, white, red, blue, green, yellow, pink, purple, orange, brown, grey, beige, maroon, navy, multi]
- pattern: [solid, striped, checked, floral, printed, embroidered, self_design, graphic, abstract, other]
- sleeve_length: [sleeveless, short, three_quarter, full, null]
- neckline: [round, v_neck, square, sweetheart, halter, boat, collar, mandarin, high_neck, off_shoulder, null]
- fit: [slim, regular, relaxed, oversized, bodycon, straight, null]
- gender: [male, female, unisex, null]
- garment_length: [cropped, waist_length, hip_length, knee_length, midi, ankle_length, floor_length, null]
- material_type: [cotton, polyester, silk, chiffon, georgette, wool, denim, linen, rayon, leather, knit, other, null]
- texture: [smooth, ribbed, knitted, sheer, textured, distressed, null]
- closure_type: [buttons, zipper, hook, drawstring, elastic, none, null]
- collar_type: [spread, mandarin, peter_pan, shawl, hooded, none, null]
- pocket_type: [side_pockets, patch_pockets, welt_pockets, cargo_pockets, none, null]
- style: [casual, formal, ethnic, western, festive, sporty, party, streetwear]
- occasion: [casual, office, festive, wedding, party, vacation, sports]
- season: [summer, winter, monsoon, spring, autumn, all_season]

Return the output in the requested JSON structure.
"""
        
        user_content = [
            {"type": "text", "text": user_prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encode_image(image_bytes)}"}}
        ]
        
        raw_response = self._call_groq(system_prompt, user_content)
        data = json.loads(raw_response)
        
        # Enforce consistency
        data["division"] = division
        data["department"] = department
        
        # Validate and return
        return FashionAttributeResponse(**data).model_dump()
