"""Canonical extraction schema and Pydantic validation models for Case 5.

Defines the controlled vocabularies for:
- cause (aligned with OSHA Fatal Four + broader workplace hazards)
- activity (normalized work task)
- equipment_normalized & equipment_text
- missing_control (preventive control that could have prevented the incident)
"""

from __future__ import annotations

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CauseType = Literal[
    "fall_from_height",
    "fall_same_level",
    "struck_by",
    "caught_in_between",
    "electrocution",
    "exposure_harmful_substance_env",
    "overexertion_ergonomic",
    "vehicle_traffic_incident",
    "other_unclear",
]

ActivityType = Literal[
    "roofing",
    "excavation_trenching",
    "scaffolding_shuttering",
    "steel_erection",
    "electrical_work",
    "demolition",
    "material_handling",
    "crane_lifting",
    "vehicle_operation",
    "painting_finishing",
    "machinery_equipment_operation",
    "other",
]

EquipmentNormalizedType = Literal[
    "ladder",
    "scaffold_platform",
    "crane_hoist",
    "forklift_loader",
    "excavator_trencher",
    "truck_vehicle",
    "power_tool_saw",
    "industrial_machine_press",
    "electrical_line_panel",
    "roof_opening_edge",
    "formwork_shoring",
    "welding_torch",
    "ppe_harness",
    "other",
    "none",
]

MissingControlType = Literal[
    "guardrail_fall_arrest",
    "trench_shoring",
    "lockout_tagout",
    "insulation_deenergising",
    "machine_guarding",
    "ppe",
    "barricade_exclusion_zone",
    "signaller_spotter",
    "training_supervision",
    "inspection_maintenance",
    "other",
    "not_determinable",
]

CAUSE_VALUES: tuple[str, ...] = get_args(CauseType)
ACTIVITY_VALUES: tuple[str, ...] = get_args(ActivityType)
EQUIPMENT_VALUES: tuple[str, ...] = get_args(EquipmentNormalizedType)
MISSING_CONTROL_VALUES: tuple[str, ...] = get_args(MissingControlType)


class AccidentExtraction(BaseModel):
    """Structured fields extracted from a single OSHA accident narrative."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    cause: CauseType = Field(
        description="Primary direct cause of injury/incident aligned with OSHA Fatal Four."
    )
    activity: ActivityType = Field(
        description="Short normalized category describing the work activity being performed."
    )
    equipment_normalized: list[EquipmentNormalizedType] = Field(
        min_length=1,
        max_length=5,
        description="Controlled equipment categories involved; ['none'] if no equipment.",
    )
    equipment_text: str = Field(
        min_length=1,
        max_length=120,
        description="Short free-text phrase naming the specific equipment from the narrative, or 'none'.",
    )
    missing_control: MissingControlType = Field(
        description="Primary preventive control that would likely have prevented the incident, or 'not_determinable'."
    )

    @field_validator("equipment_normalized")
    @classmethod
    def deduplicate_and_validate_none(
        cls, v: list[EquipmentNormalizedType]
    ) -> list[EquipmentNormalizedType]:
        # Preserve order while deduplicating
        unique = list(dict.fromkeys(v))
        if "none" in unique and len(unique) > 1:
            raise ValueError("'none' cannot be combined with other equipment categories.")
        return unique

    @model_validator(mode="after")
    def check_equipment_consistency(self) -> "AccidentExtraction":
        if self.equipment_normalized == ["none"] and self.equipment_text.lower() not in {
            "none",
            "n/a",
            "not applicable",
        }:
            # Normalize minor phrasing if equipment_normalized is ['none']
            self.equipment_text = "none"
        return self


def validate_extraction_json(raw_json: str) -> AccidentExtraction:
    """Parse and strictly validate a JSON string into AccidentExtraction."""
    return AccidentExtraction.model_validate_json(raw_json)
