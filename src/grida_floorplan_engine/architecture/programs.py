"""Building-use space programs and conservative research defaults."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpaceRequirement:
    code: str
    label: str
    aliases: tuple[str, ...]
    required: bool = True


@dataclass(frozen=True)
class BuildingUseProfile:
    key: str
    building_use: str
    total_floor_count: int
    floor_to_floor_height_mm: int
    occupant_area_factor_m2: float
    corridor_rule_id: str
    required_spaces: tuple[SpaceRequirement, ...]


def req(code: str, label: str, *aliases: str) -> SpaceRequirement:
    return SpaceRequirement(code, label, tuple(alias.upper() for alias in aliases))


COMMON_CORE = (
    req("STAIR", "계단 코어", "STAIR"),
    req("ELEVATOR", "승강기 코어", "ELEVATOR", "LIFT"),
    req("ELECTRICAL", "전기·통신실", "ELECTRICAL", "ELEC", "MDF", "TELECOM"),
    req("SHAFT", "설비 샤프트", "SHAFT", "PS", "EPS"),
)


PROFILES: dict[str, BuildingUseProfile] = {
    "sample_floorplan": BuildingUseProfile(
        "sample_floorplan",
        "기숙사형 주거시설",
        5,
        3300,
        18.0,
        "corridor_width_residential_double_loaded",
        (
            req("UNIT", "주거 유닛", "UNIT"),
            req("VESTIBULE", "현관", "VESTIBULE", "ENTRY"),
            req("BATHROOM", "욕실", "BATH", "TOILET", "WC"),
            req("STORAGE", "수납공간", "STORAGE", "CLOSET"),
            req("CORRIDOR", "공용복도", "CORRIDOR"),
            req("JANITOR", "관리·청소 공간", "JANITOR", "CLEAN"),
        ) + COMMON_CORE,
    ),
    "office": BuildingUseProfile(
        "office",
        "업무시설",
        3,
        3900,
        10.0,
        "corridor_width_general_double_loaded",
        (
            req("OPEN_OFFICE", "개방형 사무공간", "OPEN OFFICE"),
            req("MEETING", "회의실", "MEETING", "PROJECT ROOM"),
            req("PANTRY", "탕비실", "PANTRY", "BREAK"),
            req("RESTROOM", "화장실", "TOILET", "WC", "RESTROOM"),
            req("STORAGE", "창고", "STORAGE"),
            req("CORRIDOR", "직원·방문자 동선", "CORRIDOR"),
        ) + COMMON_CORE,
    ),
    "classrooms": BuildingUseProfile(
        "classrooms",
        "학교",
        4,
        3900,
        2.2,
        "corridor_width_school_double_loaded",
        (
            req("CLASSROOM", "교실", "CLASSROOM"),
            req("TEACHER", "교사 준비실", "TEACHER", "PREP"),
            req("RESTROOM", "학생 화장실", "TOILET", "WC", "RESTROOM"),
            req("ACCESSIBLE_WC", "장애인 화장실", "ACCESSIBLE WC", "BF WC"),
            req("CORRIDOR", "학교 복도", "CORRIDOR"),
        ) + COMMON_CORE,
    ),
    "hospital": BuildingUseProfile(
        "hospital",
        "의료시설",
        3,
        4200,
        12.0,
        "corridor_width_medical_double_loaded",
        (
            req("PATIENT", "환자 공간", "PATIENT", "WARD"),
            req("EXAM", "진료실", "EXAM"),
            req("TREATMENT", "처치실", "TREATMENT"),
            req("NURSE", "간호사 스테이션", "NURSE"),
            req("CLEAN", "청결물실", "CLEAN"),
            req("SOILED", "오염물실", "SOILED", "DIRTY"),
            req("MEDICAL_STORAGE", "의료창고", "MEDICAL STORAGE", "SUPPLY"),
            req("RESTROOM", "화장실", "TOILET", "WC"),
            req("CORRIDOR", "병상 이동 복도", "CORRIDOR"),
        ) + COMMON_CORE,
    ),
    "retail": BuildingUseProfile(
        "retail",
        "판매시설",
        2,
        4500,
        3.5,
        "corridor_width_general_double_loaded",
        (
            req("SHOP", "점포", "SHOP"),
            req("MALL", "중앙 몰", "MALL", "CONCOURSE"),
            req("RESTROOM", "고객 화장실", "TOILET", "WC"),
            req("STAFF", "직원·관리 공간", "STAFF", "MANAGEMENT"),
            req("SERVICE", "서비스 통로", "SERVICE"),
            req("LOADING", "하역·재고 공간", "LOADING", "STOCK"),
        ) + COMMON_CORE,
    ),
    "warehouse": BuildingUseProfile(
        "warehouse",
        "물류창고",
        1,
        4500,
        20.0,
        "corridor_width_general_double_loaded",
        (
            req("STORAGE", "고정 랙 보관영역", "STORAGE"),
            req("AISLE", "주통로·횡단통로", "AISLE", "CORRIDOR"),
            req("LOADING", "하역장·도크", "LOADING", "DOCK"),
            req("OFFICE", "관리 사무실", "OFFICE", "SERVICE 01"),
            req("RESTROOM", "화장실", "TOILET", "WC"),
            req("MECHANICAL", "설비실", "MECHANICAL", "UTILITY"),
        ),
    ),
    "hotel": BuildingUseProfile(
        "hotel",
        "숙박시설",
        5,
        3600,
        15.0,
        "corridor_width_general_double_loaded",
        (
            req("GUEST_ROOM", "객실", "GUEST ROOM"),
            req("BATHROOM", "객실 욕실", "BATH", "TOILET", "WC"),
            req("VESTIBULE", "객실 현관", "VESTIBULE", "ENTRY"),
            req("STORAGE", "객실 수납", "STORAGE", "CLOSET"),
            req("LINEN", "린넨실", "LINEN"),
            req("HOUSEKEEPING", "하우스키핑실", "HOUSEKEEPING"),
            req("CORRIDOR", "공용복도", "CORRIDOR"),
        ) + COMMON_CORE,
    ),
    "library": BuildingUseProfile(
        "library",
        "도서관",
        3,
        4200,
        4.6,
        "corridor_width_general_double_loaded",
        (
            req("READING", "열람공간", "READING"),
            req("STACKS", "서가", "STACKS"),
            req("INFORMATION", "안내·대출 공간", "INFORMATION", "CHECKOUT"),
            req("STAFF", "직원 공간", "STAFF"),
            req("RESTROOM", "화장실", "TOILET", "WC"),
            req("CORRIDOR", "서가 횡단통로", "CIRCULATION", "CORRIDOR"),
        ) + COMMON_CORE,
    ),
    "laboratory": BuildingUseProfile(
        "laboratory",
        "연구시설",
        3,
        4200,
        9.3,
        "corridor_width_general_double_loaded",
        (
            req("LAB", "일반 실험실", "LAB"),
            req("PREP", "전처리실", "PREP"),
            req("SAMPLE", "시료보관실", "SAMPLE"),
            req("CHEMICAL_STORAGE", "약품보관실", "CHEMICAL STORAGE"),
            req("WASH", "세척공간", "WASH"),
            req("OFFICE", "연구 사무공간", "OFFICE"),
            req("EMERGENCY_SHOWER", "비상 샤워·세안", "EMERGENCY SHOWER", "EYEWASH"),
            req("CORRIDOR", "연구시설 복도", "CORRIDOR"),
        ) + COMMON_CORE,
    ),
    "community_center": BuildingUseProfile(
        "community_center",
        "문화·집회시설",
        2,
        4500,
        1.0,
        "corridor_width_assembly_area_based",
        (
            req("ASSEMBLY", "객석·활동 공간", "STUDIO", "MULTI"),
            req("LOBBY", "로비·포이어", "LOBBY", "FOYER"),
            req("STAGE", "무대·발표영역", "STAGE"),
            req("BACKSTAGE", "대기실·백스테이지", "BACKSTAGE", "GREEN ROOM"),
            req("RESTROOM", "공용 화장실", "TOILET", "WC"),
            req("ACCESSIBLE_WC", "장애인 화장실", "ACCESSIBLE WC", "BF WC"),
            req("MANAGEMENT", "관리 공간", "OFFICE", "MANAGEMENT"),
        ) + COMMON_CORE,
    ),
}


def profile_for_plan(plan_name: str) -> BuildingUseProfile:
    key = plan_name.rsplit(".", 1)[0]
    if key not in PROFILES:
        raise KeyError(f"No building-use profile exists for {plan_name}.")
    return PROFILES[key]


def find_requirement_matches(
    labels: list[str],
    profile: BuildingUseProfile,
) -> dict[str, list[str]]:
    upper_labels = [label.upper() for label in labels]
    matches: dict[str, list[str]] = {}
    for requirement in profile.required_spaces:
        matched = [
            labels[index]
            for index, label in enumerate(upper_labels)
            if any(alias in label for alias in requirement.aliases)
        ]
        matches[requirement.code] = matched
    return matches
