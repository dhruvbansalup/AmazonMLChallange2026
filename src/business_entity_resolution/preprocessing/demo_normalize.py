"""
Demonstration script showing raw -> normalized values using real examples from the dataset.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from business_entity_resolution.preprocessing.normalize import EntityNormalizer

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def run_demo():
    normalizer = EntityNormalizer(strip_accents=True, ngram_size=3)

    real_examples = [
        # US sample
        {
            "id": "S1-925783039",
            "country": "US",
            "name": "Payne Énterprises, Inc.",
            "addr": "3315 Fremont Street, Peoria, IL 61604-1234",
        },
        {
            "id": "S2-004819231",
            "country": "US",
            "name": "Payne Enterprises",
            "addr": "3315 FREMONT ST, PEORIA, IL",
        },
        # India sample 1 (Plot number, PIN, legal suffix)
        {
            "id": "S1-102938475",
            "country": "India",
            "name": "Ss Food Private Limited",
            "addr": "Af-684, Nandgram Near Mother India Public School. Ph. 989, 9487203, Ghaziabad 201001",
        },
        {
            "id": "S2-817263541",
            "country": "India",
            "name": "एसएस फूड प्राइवेट लिमिटेड",
            "addr": "AF-0684, NANDGRAM NEAR MOTHER INDIA PUBLIC SCHOOL. PH. 989, GHAZIABAD, 9487203",
        },
        # India sample 2 (Parenthetical building number, Tamil script)
        {
            "id": "S1-472819034",
            "country": "India",
            "name": "Raj Investments LLP",
            "addr": "6(29), C.I.T. Colony, 2Nd Main Road Mylapore, Chennai, Tamil Nadu 600004",
        },
        {
            "id": "S3-581920384",
            "country": "India",
            "name": "ராஜ் இன்வெஸ்ட்மெண்ட்ஸ் எல்எல்பி",
            "addr": "6(29), C.I.T. COLONY, 2ND MAIN ROAD MYLAPORE, CHENNAI, Tamil Nadu",
        },
        # France sample (Accents, special characters, building number, code postal)
        {
            "id": "S1-156285671",
            "country": "France",
            "name": "<< Team Ecole & Partenaires >>",
            "addr": "175 Boulevard du Président Franklin Roosevelt, Bordeaux, 33000",
        },
        {
            "id": "S2-913506265",
            "country": "France",
            "name": "Thermal & Fils SASU",
            "addr": "20 Rue Parmentier, Dunkerque, 59140",
        },
        {
            "id": "S1-921369899",
            "country": "France",
            "name": "ZNB Club SARL",
            "addr": "5 bis Rue Pierre Dignac, La Teste-de-Buch, Nouvelle-Aquitaine",
        },
    ]

    border = "=" * 85
    subborder = "-" * 85

    print("\n" + border)
    print("       BUSINESS ENTITY RESOLUTION — NORMALIZATION DEMONSTRATION")
    print(border)

    for ex in real_examples:
        rec = normalizer.normalize_record(
            entity_id=ex["id"],
            name=ex["name"],
            address=ex["addr"],
            country=ex["country"],
        )

        print(f"\n[ID: {rec.entity_id} | Country: {rec.country}]")
        print(f"  * RAW Name          : {rec.name.raw}")
        print(f"    - Clean Name      : {rec.name.clean}")
        print(f"    - Base Name       : {rec.name.base_name}")
        print(f"    - Legal Suffix    : {rec.name.legal_suffix}")
        print(f"    - Tokens          : {rec.name.tokens}")
        print(f"    - 3-Gram Sample   : {rec.name.char_3grams[:6]} ...")

        print(f"  * RAW Address       : {rec.address.raw}")
        print(f"    - Clean Address   : {rec.address.clean}")
        print(f"    - House/Bldg Num  : {rec.address.house_number}")
        print(f"    - Postal Code     : {rec.address.postal_code}")
        print(f"    - Numeric Tokens  : {rec.address.numeric_tokens}")
        print(f"    - Std Tokens      : {rec.address.standardized_tokens}")
        print(subborder)


if __name__ == "__main__":
    run_demo()
