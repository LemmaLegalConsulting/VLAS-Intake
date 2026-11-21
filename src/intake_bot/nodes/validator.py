import re
import unicodedata
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

import yaml

from intake_bot.models.classifier import ClassificationResponse
from intake_bot.models.validator import (
    Assets,
    CashAssets,
    HouseholdIncome,
    IncomePeriod,
    InvestmentAssets,
    OtherPropertyAssets,
)
from intake_bot.services.classifier import Classifier
from intake_bot.services.gemma_classifier import (
    ClarificationExchange,
    Classification,
    GemmaCaseClassifier,
)
from intake_bot.services.phonenumber import phone_number_is_valid
from intake_bot.services.poverty import poverty_scale_income_qualifies
from intake_bot.services.reference_data import ReferenceDataLoader
from intake_bot.utils.globals import DATA_DIR


def _load_asset_exemptions() -> tuple[frozenset[str], frozenset[str]]:
    path = Path(DATA_DIR) / "asset_exemptions.yml"
    with open(path) as f:
        data = yaml.safe_load(f)

    def _norm(term: str) -> str:
        ascii_term = (
            unicodedata.normalize("NFKD", term)
            .encode("ascii", "ignore")
            .decode("ascii")
        )
        return re.sub(r"""[^a-z0-9]+""", " ", ascii_term.lower()).strip()

    return (
        frozenset(_norm(w) for w in data.get("single_words", [])),
        frozenset(_norm(p) for p in data.get("phrases", [])),
    )


class IntakeValidator:
    """
    Provides a set of asynchronous validation methods for intake screening.
    """

    class AssetCategory(str, Enum):
        ALL = "all"
        CASH = "cash"
        INVESTMENTS = "investments"
        OTHER_PROPERTY = "other_property"

    ASSET_CATEGORY_STATE_KEYS = (
        "assets_cash_accounts",
        "assets_investments",
        "assets_other_property",
    )

    ASSET_VALIDATION_MODELS = {  # noqa: RUF012 - immutable class-level registry
        AssetCategory.ALL: Assets,
        AssetCategory.CASH: CashAssets,
        AssetCategory.INVESTMENTS: InvestmentAssets,
        AssetCategory.OTHER_PROPERTY: OtherPropertyAssets,
    }

    ASSET_EXEMPT_SINGLE_WORDS, ASSET_EXEMPT_PHRASES = _load_asset_exemptions()

    def __init__(self, classifier: Classifier | GemmaCaseClassifier | None = None):
        self.reference_data = ReferenceDataLoader()
        self.classifier = classifier if classifier is not None else Classifier()

    @classmethod
    def assets_validate(
        cls,
        assets: list[dict] | None,
        category: AssetCategory | str = AssetCategory.ALL,
    ) -> Assets:
        if isinstance(category, str):
            category = cls.AssetCategory(category)
        model = cls.ASSET_VALIDATION_MODELS[category]
        return model.model_validate(assets or [])

    @staticmethod
    def assets_normalize_name(asset_name: str) -> str:
        ascii_name = (
            unicodedata.normalize("NFKD", asset_name)
            .encode("ascii", "ignore")
            .decode("ascii")
        )
        return re.sub(r"""[^a-z0-9]+""", " ", ascii_name.lower()).strip()

    @classmethod
    def assets_is_exempt(cls, asset_name: str) -> bool:
        normalized_name = cls.assets_normalize_name(asset_name)
        if not normalized_name:
            return False

        if normalized_name in cls.ASSET_EXEMPT_SINGLE_WORDS:
            return True

        return any(phrase in normalized_name for phrase in cls.ASSET_EXEMPT_PHRASES)

    @classmethod
    def assets_filter_countable_entries(cls, asset_entries: list[dict]) -> list[dict]:
        filtered_entries: list[dict] = []

        for asset_entry in asset_entries:
            for asset_name, value in asset_entry.items():
                if not isinstance(value, int) or isinstance(value, bool):
                    raise ValueError(  # noqa: TRY004 - validation API uses ValueError
                        f"Asset value for '{asset_name}' must be an integer, got {type(value).__name__}"
                    )
                if value < 0:
                    raise ValueError(
                        f"Asset value for '{asset_name}' must be non-negative, got {value}"
                    )
                if cls.assets_is_exempt(asset_name):
                    continue
                filtered_entries.append({asset_name: value})

        return filtered_entries

    @staticmethod
    def assets_merge_entries(existing: list[dict], updates: list[dict]) -> list[dict]:
        totals: dict[str, int] = {}

        for asset_entry in [*existing, *updates]:
            for asset_name, value in asset_entry.items():
                totals[asset_name] = totals.get(asset_name, 0) + int(value)

        return [{asset_name: value} for asset_name, value in totals.items()]

    @classmethod
    def assets_entries_from_state(cls, state_value: dict | None) -> list[dict]:
        if not isinstance(state_value, dict):
            return []
        return cls.assets_filter_countable_entries(
            [
                entry.root
                for entry in cls.assets_validate(
                    state_value.get("listing", []), cls.AssetCategory.ALL
                ).root
            ]
        )

    @classmethod
    def assets_combine_partial(
        cls, state: dict, overrides: dict[str, list[dict]] | None = None
    ) -> list[dict]:
        overrides = overrides or {}
        merged_assets: list[dict] = []

        for state_key in cls.ASSET_CATEGORY_STATE_KEYS:
            asset_entries = overrides.get(
                state_key,
                cls.assets_entries_from_state(state.get(state_key)),
            )
            merged_assets = cls.assets_merge_entries(merged_assets, asset_entries)

        return cls.assets_filter_countable_entries(merged_assets)

    @classmethod
    def assets_clear_partial_state(cls, state: dict) -> None:
        for state_key in cls.ASSET_CATEGORY_STATE_KEYS:
            state.pop(state_key, None)

    @classmethod
    def assets_prompt_text(cls, assets: list[dict], language: str = "English") -> str:
        normalized_language = language.strip().lower()
        if not assets:
            return (
                "No se han reportado bienes contables hasta ahora."
                if normalized_language == "spanish"
                else "No countable assets have been reported so far."
            )

        labels = {
            "spanish": {
                "cash": "efectivo",
                "savings": "ahorros",
                "savings account": "cuenta de ahorros",
                "checking": "cuenta corriente",
                "checking account": "cuenta corriente",
                "jewelry": "joyas",
                "vacant land": "terreno baldío",
                "land": "terreno",
                "investments": "inversiones",
                "stocks": "acciones",
                "bonds": "bonos",
                "crypto": "criptomonedas",
                "business assets": "bienes del negocio",
                "truck": "camioneta",
                "vehicle": "vehículo",
                "car": "vehículo",
            }
        }.get(normalized_language, {})
        asset_lines = []
        for asset_entry in cls.assets_filter_countable_entries(assets):
            for asset_name, value in asset_entry.items():
                label = labels.get(asset_name.lower(), asset_name)
                asset_lines.append(f"{label}: ${value:,}")
        if len(asset_lines) == 1:
            return asset_lines[0]
        conjunction = "y" if normalized_language == "spanish" else "and"
        return f"{', '.join(asset_lines[:-1])} {conjunction} {asset_lines[-1]}"

    async def check_phone_number(self, phone_number: str) -> tuple[bool, str]:
        """
        Validate a phone number and return its validity status and normalized format.

        Args:
            phone_number (str): The phone number string to validate.

        Returns:
            tuple[bool, str]: A tuple containing:
                - bool: True if the phone number is valid, False otherwise.
                - str: The normalized/formatted phone number if valid, or the original input if invalid.
        """
        valid, phone_number = phone_number_is_valid(phone_number=phone_number)
        return valid, phone_number

    async def check_date_of_birth(self, dob_string: str) -> tuple[bool, str]:
        """
        Validate a date of birth and return its validity status and ISO format (YYYY-MM-DD).

        Args:
            dob_string (str): The date of birth string to validate. Ideally in ISO format (YYYY-MM-DD),
                            but the validator attempts to parse various common formats.

        Returns:
            tuple[bool, str]: A tuple containing:
                - bool: True if the date of birth is valid and in the past, False otherwise.
                - str: The ISO formatted date (YYYY-MM-DD) if valid, or empty string if invalid.
        """
        cleaned = self._normalize_spanish_months(dob_string.strip())

        # Common date formats
        formats = [
            "%m/%d/%Y",
            "%m-%d-%Y",
            "%Y-%m-%d",
            "%B %d, %Y",
            "%b %d, %Y",
            "%m/%d/%y",
            "%m-%d-%y",
            "%d %B %Y",
            "%d %b %Y",
        ]
        for fmt in formats:
            try:
                dob = datetime.strptime(cleaned, fmt)
                if dob.date() >= datetime.now(tz=UTC).astimezone().date():
                    return False, ""
                return True, dob.strftime("%Y-%m-%d")
            except ValueError:
                continue
        return False, ""

    @staticmethod
    def _normalize_spanish_months(text: str) -> str:
        """Replace Spanish month names and strip the 'de' preposition so
        standard strptime formats can parse the result."""
        _SPANISH_MONTHS = {
            "enero": "January",
            "febrero": "February",
            "marzo": "March",
            "abril": "April",
            "mayo": "May",
            "junio": "June",
            "julio": "July",
            "agosto": "August",
            "septiembre": "September",
            "octubre": "October",
            "noviembre": "November",
            "diciembre": "December",
        }
        lowered = text.lower()
        for es, en in _SPANISH_MONTHS.items():
            if es in lowered:
                lowered = lowered.replace(es, en)
                break
        # Strip Spanish preposition "de" between date parts (e.g. "8 de July de 1980")
        lowered = re.sub(r"\bde\b", "", lowered).strip()
        lowered = re.sub(r"\s{2,}", " ", lowered)
        return lowered

    async def check_ssn_last_4(self, ssn_last_4: str) -> tuple[bool, str]:
        """
        Validate the last 4 digits of a social security number.

        Args:
            ssn_last_4 (str): The last 4 digits of SSN (accepts various formats like XXXX, XXX-X, X-XXX, X-X-XX, etc.)

        Returns:
            tuple[bool, str]: A tuple containing:
                - bool: True if valid (exactly 4 digits after removing separators), False otherwise.
                - str: The 4-digit SSN if valid, or empty string if invalid.
        """
        cleaned = ssn_last_4.strip().replace("-", "").replace(" ", "").replace("_", "")
        if len(cleaned) == 4 and cleaned.isdigit():
            return True, cleaned
        return False, ""

    async def check_service_area(self, location: str) -> dict:
        """
        Check if the caller's location or legal problem occurred in an eligible service area.
        Returns a structured result dict with keys:
          - outcome: str — "exact_match", "suggested", "ambiguous", "unserved",
                     "unknown"
          - canonical_name: str | None
          - fips: int | None
          - is_eligible: bool | None
          - candidates: list[str]
          - match_type: str | None
        """
        return self.reference_data.resolve_service_area(location)

    async def check_case_type(
        self,
        case_description: str,
        language: str = "English",
        *,
        exchange: ClarificationExchange | None = None,
    ) -> ClassificationResponse | Classification:
        """Classify the issue through the configured classifier, never by fallback."""
        if isinstance(self.classifier, GemmaCaseClassifier):
            return await self.classifier.classify(case_description, language, exchange)
        return await self.classifier.classify(
            problem_description=case_description, language=language
        )

    async def check_income(
        self, income: HouseholdIncome, household_size: int | None = None
    ) -> tuple[bool, int, int]:
        """
        Check the caller's income eligibility.
        """
        total_monthly_income = 0
        for member_income in income.root.values():
            for income_detail in member_income.root.values():
                amt = income_detail.amount
                if not isinstance(amt, int) or isinstance(amt, bool):
                    raise ValueError(  # noqa: TRY004 - validation API uses ValueError
                        f"Non-integer income amount: {amt}"
                    )
                if amt < 0:
                    raise ValueError(f"Negative income amount: {amt}")
                period = income_detail.period
                if period == IncomePeriod.ANNUALLY:
                    total_monthly_income += amt / 12
                elif period == IncomePeriod.MONTHLY:
                    total_monthly_income += amt
                elif period == IncomePeriod.WEEKLY:
                    total_monthly_income += (amt * 52) / 12
                elif period == IncomePeriod.BIWEEKLY:
                    total_monthly_income += (amt * 26) / 12
                elif period == IncomePeriod.SEMI_MONTHLY:
                    total_monthly_income += amt * 2
                elif period == IncomePeriod.QUARTERLY:
                    total_monthly_income += (amt * 4) / 12
                else:
                    raise ValueError(f"""Unknown period: {period}""")
        total_monthly_income = int(total_monthly_income)
        if household_size is None or household_size < 1:
            household_size = max(len(income.root.keys()), 1)
        is_eligible = poverty_scale_income_qualifies(
            total_monthly_income=total_monthly_income,
            household_size=household_size,
            multiplier=3.0,
        )
        return bool(is_eligible), total_monthly_income, household_size

    async def check_assets(self, assets: Assets) -> tuple[bool, int]:
        vlas_assets_limit: int = 10_000

        total_value = 0
        countable_entries = self.assets_filter_countable_entries(
            [entry.root for entry in assets.root]
        )
        for asset_entry in countable_entries:
            for value in asset_entry.values():
                if not isinstance(value, int) or isinstance(value, bool):
                    raise ValueError(  # noqa: TRY004 - validation API uses ValueError
                        f"Non-integer asset value: {value}"
                    )
                if value < 0:
                    raise ValueError(f"Negative asset value: {value}")
                total_value += value
        is_eligible: bool = vlas_assets_limit >= total_value
        return is_eligible, total_value

    async def check_household_composition(
        self, adults: int, children: int
    ) -> tuple[bool, int]:
        """
        Validate household composition numbers.

        Args:
            adults (int): Number of adults in the household (excluding anyone who has perpetrated domestic violence against you)
            children (int): Number of children in the household (under 18)

        Returns:
            tuple[bool, int]: (is_valid, total_household_size)
        """
        if (
            not isinstance(adults, int)
            or isinstance(adults, bool)
            or not isinstance(children, int)
            or isinstance(children, bool)
        ):
            return False, 0

        if adults < 1:
            return False, 0

        if children < 0:
            return False, 0

        total_size = adults + children

        if total_size > 25:  # Sanity check for unreasonable values
            return False, 0

        return True, total_size
