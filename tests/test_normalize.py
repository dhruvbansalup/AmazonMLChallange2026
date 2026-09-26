"""
Unit tests for business entity normalization pipeline.
Uses real test and training dataset examples from US, India, and France.
"""

import unittest
import sys
import os

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from business_entity_resolution.preprocessing.normalize import (
    clean_text,
    normalize_unicode,
    normalize_whitespace,
    normalize_separators,
    tokenize,
    extract_numeric_tokens,
    extract_postal_code,
    extract_house_number,
    extract_legal_suffix,
    standardize_address_tokens,
    get_char_ngrams,
    get_char_ngram_set,
    EntityNormalizer,
)


class TestNormalization(unittest.TestCase):
    def setUp(self):
        self.normalizer = EntityNormalizer(strip_accents=True, ngram_size=3)

    def test_unicode_accents_and_multilingual(self):
        # US sample with accent: Payne Énterprises -> payne enterprises
        cleaned_us = clean_text("Payne Énterprises")
        self.assertEqual(cleaned_us, "payne enterprises")

        # France sample with accents: 175 Boulevard du Président Franklin Roosevelt
        cleaned_fr = clean_text("175 Boulevard du Président Franklin Roosevelt")
        self.assertEqual(cleaned_fr, "175 boulevard du president franklin roosevelt")

        # Indian non-Latin script preservation (Tamil & Devanagari)
        tamil_raw = "ராஜ் இன்வெஸ்ட்மெண்ட்ஸ் எல்எல்பி"
        cleaned_tamil = clean_text(tamil_raw)
        self.assertIn("ராஜ்", cleaned_tamil)

        devanagari_raw = "एसएस फूड प्राइवेट लिमिटेड"
        cleaned_dev = clean_text(devanagari_raw)
        self.assertIn("एसएस", cleaned_dev)

    def test_separators_and_punctuation(self):
        # Ampersand expansion
        cleaned_amp = clean_text("Thermal & Fils SASU")
        self.assertEqual(cleaned_amp, "thermal and fils sasu")

        # Angle brackets & special symbols
        cleaned_symbols = clean_text("<< Team Ecole | Bordeaux >>")
        self.assertEqual(cleaned_symbols, "team ecole bordeaux")

        # Whitespace collapsing
        cleaned_ws = clean_text("  Dahlia   Power \t\t Reliable\nScientific LLC   ")
        self.assertEqual(cleaned_ws, "dahlia power reliable scientific llc")

        # Preserving meaningful alphanumeric hyphens (e.g., E-3A, 1056-1060, AF-0684)
        self.assertEqual(clean_text("E-3A Kanti Chandra Road"), "e-3a kanti chandra road")
        self.assertEqual(clean_text("1056-1060 BELDEN AVE"), "1056-1060 belden ave")
        self.assertEqual(clean_text("AF-0684, NANDGRAM"), "af-0684 nandgram")

    def test_building_number_extraction(self):
        # US addresses
        self.assertEqual(extract_house_number("85 Wayne Avenue, Ticonderoga, NY"), "85")
        self.assertEqual(extract_house_number("3315 Fremont Street, Peoria, IL"), "3315")
        self.assertEqual(extract_house_number("1056-1060 BELDEN AVE, PO BOX 8807"), "1056-1060")

        # Indian plot / complex formats
        self.assertEqual(extract_house_number("6(29), C.I.T. Colony, 2Nd Main Road"), "6(29)")
        self.assertEqual(extract_house_number("Af-684, Nandgram Near Mother India"), "af-684")
        self.assertEqual(extract_house_number("E-3A Kanti Chandra Road"), "e-3a")

        # French building format
        self.assertEqual(extract_house_number("5 bis Rue Pierre Dignac"), "5 bis")
        self.assertEqual(extract_house_number("329 Avenue de Dunkerque"), "329")

        # Empty / non-numeric
        self.assertIsNone(extract_house_number("KANSAS CITY, MO"))

    def test_postal_code_extraction(self):
        # India 6-digit PIN
        pin = extract_postal_code("Mylapore, Chennai, Tamil Nadu 600004", country="India")
        self.assertEqual(pin, "600004")

        # US 5-digit and ZIP+4
        zip5 = extract_postal_code("Peoria, IL 61604, USA", country="US")
        self.assertEqual(zip5, "61604")
        zip9 = extract_postal_code("Peoria, IL 61604-1234, USA", country="US")
        self.assertEqual(zip9, "61604-1234")

        # France 5-digit postal code
        cp_fr = extract_postal_code("Rue Parmentier, 59140 Dunkerque", country="France")
        self.assertEqual(cp_fr, "59140")

    def test_numeric_tokens_extraction(self):
        addr = "Af-684, Nandgram Near Mother India Public School. Ph. 989, 9487203, Ghaziabad 201001"
        clean = clean_text(addr)
        nums = extract_numeric_tokens(clean)
        self.assertTrue(any("684" in t for t in nums))
        self.assertIn("989", nums)
        self.assertIn("9487203", nums)
        self.assertIn("201001", nums)

    def test_legal_suffix_extraction(self):
        # US suffixes
        base, suffix = extract_legal_suffix("Maure Williams Colombier Inc.")
        self.assertEqual(base, "maure williams colombier")
        self.assertEqual(suffix, "inc")

        base_llc, suffix_llc = extract_legal_suffix("Dahlia Power Reliable Scientific LLC")
        self.assertEqual(base_llc, "dahlia power reliable scientific")
        self.assertEqual(suffix_llc, "llc")

        # India suffixes
        base_pvt, suffix_pvt = extract_legal_suffix("Ss Food Private Limited")
        self.assertEqual(base_pvt, "ss food")
        self.assertEqual(suffix_pvt, "private limited")

        base_llp, suffix_llp = extract_legal_suffix("Raj Investments LLP")
        self.assertEqual(base_llp, "raj investments")
        self.assertEqual(suffix_llp, "llp")

        # France suffixes
        base_sarl, suffix_sarl = extract_legal_suffix("ZNB Club SARL")
        self.assertEqual(base_sarl, "znb club")
        self.assertEqual(suffix_sarl, "sarl")

        base_sasu, suffix_sasu = extract_sasu = extract_legal_suffix("Thermal & Fils SASU")
        self.assertEqual(base_sasu, "thermal and fils")
        self.assertEqual(suffix_sasu, "sasu")

    def test_standardize_address_tokens(self):
        tokens = tokenize("3315 fremont st peoria il ave rd")
        std = standardize_address_tokens(tokens)
        self.assertEqual(std, ["3315", "fremont", "street", "peoria", "il", "avenue", "road"])

    def test_char_ngrams(self):
        ngrams = get_char_ngrams("dahlia", n=3, pad=True)
        # With padding "  dahlia  ":
        self.assertIn("  d", ngrams)
        self.assertIn("dah", ngrams)
        self.assertIn("ahl", ngrams)
        self.assertIn("a  ", ngrams)

        ngram_set = get_char_ngram_set("dahlia", n=3, pad=False)
        self.assertEqual(ngram_set, {"dah", "ahl", "hli", "lia"})

    def test_end_to_end_record_normalization(self):
        record = self.normalizer.normalize_record(
            entity_id="S1-925783039",
            name="Payne Énterprises, Inc.",
            address="3315 Fremont St., Peoria, IL 61604",
            country="US",
        )
        self.assertEqual(record.name.clean, "payne enterprises inc")
        self.assertEqual(record.name.base_name, "payne enterprises")
        self.assertEqual(record.name.legal_suffix, "inc")
        self.assertEqual(record.address.house_number, "3315")
        self.assertEqual(record.address.postal_code, "61604")
        self.assertIn("street", record.address.standardized_tokens)
        self.assertIn("3315", record.address.numeric_tokens)
        self.assertEqual(record.country, "US")


if __name__ == "__main__":
    unittest.main()
