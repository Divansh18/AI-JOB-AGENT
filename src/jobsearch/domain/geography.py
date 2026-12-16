"""Static geography tables used by location extraction.

Why this exists: location eligibility is "India, or remote and open to India".
Anything the extractor cannot place used to fall through as "unknown" and pass
the filter, so any country missing from the table (Kuwait, Serbia, Malaysia...)
leaked through. These tables cover every country plus the cities most often
seen on ATS boards. Names that are also ordinary words or US states
(Georgia, Chad, Jersey, Turkey as a food, ...) are deliberately left out.
"""

from __future__ import annotations

# code -> (display name, regex aliases). Aliases are matched on accent-folded,
# lower-cased text with word boundaries added by the caller.
EXTRA_COUNTRIES: dict[str, tuple[str, list[str]]] = {
    "AE": ("United Arab Emirates", [r"abu dhabi"]),
    "AF": ("Afghanistan", [r"afghanistan", r"kabul"]),
    "AL": ("Albania", [r"albania", r"tirana"]),
    "AM": ("Armenia", [r"armenia", r"yerevan"]),
    "AZ": ("Azerbaijan", [r"azerbaijan", r"baku"]),
    "BA": ("Bosnia and Herzegovina", [r"bosnia", r"sarajevo"]),
    "BD": ("Bangladesh", [r"bangladesh", r"dhaka"]),
    "BG": ("Bulgaria", [r"bulgaria", r"sofia"]),
    "BH": ("Bahrain", [r"bahrain", r"manama"]),
    "BO": ("Bolivia", [r"bolivia"]),
    "BY": ("Belarus", [r"belarus", r"minsk"]),
    "CL": ("Chile", [r"chile", r"santiago"]),
    "CO": ("Colombia", [r"colombia", r"bogota", r"medellin"]),
    "CR": ("Costa Rica", [r"costa rica", r"san jose, costa rica"]),
    "CY": ("Cyprus", [r"cyprus", r"nicosia", r"limassol"]),
    "CZ": ("Czechia", [r"czechia", r"czech republic", r"prague", r"praha", r"brno"]),
    "DO": ("Dominican Republic", [r"dominican republic", r"santo domingo"]),
    "DZ": ("Algeria", [r"algeria", r"algiers"]),
    "EC": ("Ecuador", [r"ecuador", r"quito"]),
    "EG": ("Egypt", [r"egypt", r"cairo"]),
    "FI": ("Finland", [r"finland", r"helsinki"]),
    "GH": ("Ghana", [r"ghana", r"accra"]),
    "GR": ("Greece", [r"greece", r"athens"]),
    "GT": ("Guatemala", [r"guatemala"]),
    "HK": ("Hong Kong", [r"hong kong"]),
    "HN": ("Honduras", [r"honduras"]),
    "HR": ("Croatia", [r"croatia", r"zagreb"]),
    "ID": ("Indonesia", [r"indonesia", r"jakarta"]),
    "IQ": ("Iraq", [r"iraq", r"baghdad"]),
    "IR": ("Iran", [r"iran", r"tehran"]),
    "JM": ("Jamaica", [r"jamaica"]),
    "JO": ("Jordan", [r"jordan", r"amman"]),
    "KE": ("Kenya", [r"kenya", r"nairobi"]),
    "KH": ("Cambodia", [r"cambodia", r"phnom penh"]),
    "KW": ("Kuwait", [r"kuwait"]),
    "KZ": ("Kazakhstan", [r"kazakhstan", r"almaty", r"astana"]),
    "LB": ("Lebanon", [r"lebanon", r"beirut"]),
    "LK": ("Sri Lanka", [r"sri lanka", r"colombo"]),
    "LT": ("Lithuania", [r"lithuania", r"vilnius"]),
    "LU": ("Luxembourg", [r"luxembourg"]),
    "LV": ("Latvia", [r"latvia", r"riga"]),
    "MA": ("Morocco", [r"morocco", r"casablanca"]),
    "MD": ("Moldova", [r"moldova", r"chisinau"]),
    "ME": ("Montenegro", [r"montenegro", r"podgorica"]),
    "MK": ("North Macedonia", [r"north macedonia", r"macedonia", r"skopje"]),
    "MM": ("Myanmar", [r"myanmar"]),
    "MT": ("Malta", [r"malta", r"valletta"]),
    "MY": ("Malaysia", [r"malaysia", r"kuala lumpur", r"penang", r"johor"]),
    "NG": ("Nigeria", [r"nigeria", r"lagos", r"abuja"]),
    "NO": ("Norway", [r"norway", r"oslo"]),
    "NP": ("Nepal", [r"nepal", r"kathmandu"]),
    "NZ": ("New Zealand", [r"new zealand", r"auckland", r"wellington"]),
    "OM": ("Oman", [r"oman", r"muscat"]),
    "PA": ("Panama", [r"panama"]),
    "PE": ("Peru", [r"peru", r"lima, peru"]),
    "PH": ("Philippines", [r"philippines", r"manila", r"cebu"]),
    "PK": ("Pakistan", [r"pakistan", r"karachi", r"lahore", r"islamabad"]),
    "PR": ("Puerto Rico", [r"puerto rico"]),
    "QA": ("Qatar", [r"qatar", r"doha"]),
    "RO": ("Romania", [r"romania", r"bucharest", r"cluj", r"iasi"]),
    "RS": ("Serbia", [r"serbia", r"belgrade", r"novi sad"]),
    "RU": ("Russia", [r"russia", r"moscow"]),
    "SI": ("Slovenia", [r"slovenia", r"ljubljana"]),
    "SK": ("Slovakia", [r"slovakia", r"bratislava"]),
    "TN": ("Tunisia", [r"tunisia", r"tunis"]),
    "TR": ("Turkey", [r"turkiye", r"istanbul", r"ankara"]),
    "TW": ("Taiwan", [r"taiwan", r"taipei"]),
    "TZ": ("Tanzania", [r"tanzania"]),
    "UA": ("Ukraine", [r"ukraine", r"kyiv", r"kiev", r"lviv"]),
    "UG": ("Uganda", [r"uganda", r"kampala"]),
    "UZ": ("Uzbekistan", [r"uzbekistan", r"tashkent"]),
    "VE": ("Venezuela", [r"venezuela", r"caracas"]),
    "VN": ("Vietnam", [r"vietnam", r"viet nam", r"hanoi", r"ho chi minh"]),
    "ZA": ("South Africa", [r"south africa", r"johannesburg", r"cape town"]),
    "ZW": ("Zimbabwe", [r"zimbabwe", r"harare"]),
}

# Extra aliases merged into countries that already exist in extract.py.
EXTRA_ALIASES: dict[str, list[str]] = {
    "GB": [r"england", r"scotland", r"wales", r"northern ireland", r"manchester", r"edinburgh", r"cambridge, uk"],
    "DE": [r"hamburg", r"frankfurt", r"cologne", r"stuttgart", r"dusseldorf"],
    "FR": [r"lyon", r"toulouse", r"marseille"],
    "NL": [r"rotterdam", r"utrecht", r"eindhoven"],
    "CH": [r"basel", r"lausanne"],
    "ES": [r"valencia", r"seville"],
    "IT": [r"turin", r"naples"],
    "SE": [r"gothenburg", r"malmo"],
    "PL": [r"wroclaw", r"gdansk", r"poznan"],
    "PT": [r"porto"],
    "AU": [r"brisbane", r"perth", r"canberra"],
    "CA": [r"ottawa", r"calgary", r"waterloo, on"],
    "BR": [r"rio de janeiro", r"brasilia"],
    "MX": [r"guadalajara", r"monterrey"],
    "CN": [r"shenzhen", r"hangzhou", r"guangzhou"],
    "JP": [r"osaka", r"kyoto"],
    "KR": [r"busan"],
    "IL": [r"jerusalem", r"haifa"],
    "SG": [],
    "TH": [],
}

# US state postal codes used after a comma, as in "Pittsburgh, PA".
US_STATE_CODES = [
    "ak", "az", "ca", "co", "ct", "dc", "fl", "ga", "ia", "il", "ks", "ky", "ma", "md", "mi", "mn",
    "mo", "ms", "mt", "nc", "nd", "ne", "nh", "nj", "nm", "nv", "ny", "oh", "pa", "ri", "sc", "sd",
    "tn", "tx", "ut", "va", "vt", "wa", "wi", "wv", "wy",
]
# Left out because text is matched lower-cased and they are ordinary words or
# other countries: or, ok, me, hi, la, id (Jakarta, ID), al, in (India), de, ar.

US_CITIES = [
    "sf", "nyc", "sfo",
    "dallas", "houston", "pittsburgh", "philadelphia", "miami", "phoenix", "san jose", "palo alto",
    "sunnyvale", "redwood city", "san carlos", "raleigh", "nashville", "salt lake city", "minneapolis",
    "detroit", "baltimore", "portland, or", "cambridge, ma", "kirkland", "bellevue", "irvine",
    "santa clara", "south san francisco", "brooklyn", "boulder", "pasadena", "charlotte, nc",
    "san antonio", "las vegas", "orlando", "tampa", "columbus, oh", "cleveland", "st\\. louis",
]
