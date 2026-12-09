"""Ingestion: format, encoding and delimiter detection; CSV, Excel and JSON readers; column naming."""
from __future__ import annotations

import io
import json
import zipfile

import pandas as pd
import pytest

from dataintel.errors import IngestionError, UnsupportedFormatError
from dataintel.ingestion import (clean_column_names, detect_delimiter, detect_encoding, detect_format, ingest_bytes,
                                 ingest_file, looks_binary)


def test_column_names_become_sql_friendly_unique_and_keep_the_original():
    cols, mapping = clean_column_names(["Order ID", "orderDate", "Unit Price ($)", "", "Unnamed: 4", "select",
                                        "2024 Sales", "Order ID", "%"])
    assert cols == ["order_id", "order_date", "unit_price", "column_4", "column_5", "select_", "c_2024_sales",
                    "order_id_2", "column_9"]
    assert mapping["unit_price"] == "Unit Price ($)" and mapping["order_id_2"] == "Order ID"


# --------------------------------------------------------------------------- detection

@pytest.mark.parametrize("name,head,fmt", [
    ("a.csv", b"a,b\n1,2", "csv"), ("a.TSV", b"a\tb", "csv"), ("a.xlsx", b"PK\x03\x04", "excel"),
    ("a.json", b"[{}]", "json"), ("a.ndjson", b'{"a":1}\n', "jsonl"), ("upload", b"PK\x03\x04rest", "excel"),
    ("upload", b'  {"a": 1}', "json"), ("upload", b"x;y\n1;2", "csv"), ("u16.csv", "a,b".encode("utf-16"), "csv"),
])
def test_format_detection_uses_the_extension_then_the_content(name, head, fmt):
    assert detect_format(name, head) == fmt


@pytest.mark.parametrize("name,head", [
    ("a.csv", b"%PDF-1.7 ..."), ("photo", b"\x89PNG\r\n\x1a\n...."), ("blob", b"\x00\x01\x02abc"), ("empty", b"   "),
    ("prog.json", b"\x7fELF\x02\x01"),
])
def test_binary_or_empty_content_is_rejected(name, head):
    with pytest.raises(UnsupportedFormatError):
        detect_format(name, head)


def test_text_with_many_control_characters_is_binary():
    assert looks_binary(b"\x01\x02\x03" * 10 + b"abc") and not looks_binary(b"a,b\r\n1,2\t3\x0c")


def test_encoding_detection():
    assert detect_encoding("café,1\n".encode()) == "utf-8-sig"
    assert detect_encoding(("café au lait,1\n" * 20).encode("cp1252")) == "cp1252"
    assert detect_encoding("a,b".encode("utf-16")) == "utf-16"
    assert detect_encoding(b"\x81\x8d" + b"abc" * 20) == "latin-1"  # bytes cp1252 does not define
    cut = b"a" * 1_999_999 + "é".encode()  # a character split by the 2 MB sample boundary is still UTF-8
    assert detect_encoding(cut) == "utf-8-sig"


@pytest.mark.parametrize("text,delimiter", [
    ("a;b;c\n1;2;3\n4;5;6", ";"), ("a\tb\n1\t2\n3\t4", "\t"), ("a|b|c\n1|2|3", "|"), ("a,b\n1,2", ","),
    ("", ","), ("value\n1\n2\n3", ","),
])
def test_delimiter_detection(text, delimiter):
    assert detect_delimiter(text) == delimiter


# --------------------------------------------------------------------------- CSV

def test_semicolon_files_use_decimal_commas():
    ing = ingest_bytes(b"name;amount\nA;1,5\nB;2,25\n", "eu.csv")
    assert ing.primary["amount"].tolist() == [1.5, 2.25] and ing.details["delimiter"] == ";"


def test_headerless_csv_gets_generated_names():
    ing = ingest_bytes(b"1,2,3\n4,5,6\n", "nums.csv")
    assert list(ing.primary.columns) == ["c_0", "c_1", "c_2"] and len(ing.primary) == 2
    assert any("No header" in w for w in ing.warnings) and ing.details["header"] is False


def test_na_tokens_are_missing_but_the_code_na_is_kept():
    df = ingest_bytes(b"region,sales\nNA,1\nEU,N/A\nUS,#DIV/0!\n", "r.csv").primary
    assert df["region"].tolist() == ["NA", "EU", "US"] and df["sales"].isna().tolist() == [False, True, True]


def test_malformed_lines_are_skipped_with_a_warning():
    ing = ingest_bytes(b"a,b\n1,2\n3,4,5,6\n7,8\n", "bad.csv")
    assert ing.primary.values.tolist() == [[1, 2], [7, 8]]  # pandas alone kept only [5, 6] (as an index shift)
    assert any("Skipped 1 malformed" in w for w in ing.warnings) and ing.details["malformed_lines_skipped"] == 1


def test_an_unquoted_delimiter_in_text_never_shifts_values_into_other_columns():
    ing = ingest_bytes(b"name,amount,city\nAnn,10,Rome\nSmith, John,100,Paris\nCy,30,Kyiv\n", "people.csv")
    assert ing.primary.values.tolist() == [["Ann", 10, "Rome"], ["Cy", 30, "Kyiv"]]


@pytest.mark.parametrize("data", [b"a,b\n1,2,\n3,4,\n", b"a,b\n1,2\n3,4,\n"])
def test_trailing_delimiters_are_ignored(data):
    ing = ingest_bytes(data, "trailing.csv")
    assert ing.primary.values.tolist() == [[1, 2], [3, 4]] and list(ing.primary.columns) == ["a", "b"]
    assert not any("Skipped" in w for w in ing.warnings)


def test_utf16_and_cp1252_files_are_read():
    assert ingest_bytes("city,n\nKöln,1\n".encode("utf-16"), "de.csv").primary["city"].tolist() == ["Köln"]
    assert ingest_bytes("city,n\nKöln,1\n".encode("cp1252"), "de.csv").primary["city"].tolist() == ["Köln"]


# --------------------------------------------------------------------------- Excel

def _xlsx(sheets: dict[str, pd.DataFrame]) -> bytes:
    pytest.importorskip("openpyxl")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, frame in sheets.items():
            frame.to_excel(xw, sheet_name=name, index=False)
    return buf.getvalue()


def test_sheets_with_the_same_columns_are_merged_with_their_sheet_name():
    a = pd.DataFrame({"month": ["Jan", "Feb"], "sales": [1, 2]})
    ing = ingest_bytes(_xlsx({"2023": a, "2024": a.assign(sales=[3, 4])}), "book.xlsx")
    df = ing.primary
    assert list(ing.tables) == ["book"] and len(df) == 4 and set(df["source_sheet"]) == {"2023", "2024"}
    assert any("Merged 2 sheets" in w for w in ing.warnings) and ing.details["sheets"] == {"2023": 2, "2024": 2}


def test_sheets_with_different_columns_stay_separate_and_the_largest_is_primary():
    ing = ingest_bytes(_xlsx({"orders": pd.DataFrame({"id": [1, 2, 3], "v": [1, 2, 3]}),
                              "Notes": pd.DataFrame({"text": ["x"]})}), "multi.xlsx")
    assert set(ing.tables) == {"multi_orders", "multi_notes"} and ing.primary_table == "multi_orders"


def test_an_empty_workbook_and_a_fake_one_are_rejected():
    with pytest.raises(IngestionError, match="no data"):
        ingest_bytes(_xlsx({"Sheet1": pd.DataFrame()}), "empty.xlsx")
    with pytest.raises(IngestionError, match="could not read"):
        ingest_bytes(b"this is not a workbook", "fake.xlsx")


def test_a_workbook_that_would_unpack_to_far_more_than_its_size_is_refused_before_reading():
    buf = io.BytesIO()  # a "zip bomb" dressed as a workbook: 30 MB of zeros packs into about 30 KB
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("xl/worksheets/sheet1.xml", b"0" * (30 * 2**20))
    with pytest.raises(IngestionError, match="would unpack to 30 MB"):
        ingest_bytes(buf.getvalue(), "bomb.xlsx")
    with pytest.raises(IngestionError, match="could not be opened"):
        ingest_bytes(b"PK broken", "broken.xlsx")


# --------------------------------------------------------------------------- JSON

def test_nested_json_is_flattened_and_lists_become_json_text():
    data = [{"id": 1, "customer": {"name": "A", "address": {"city": "X"}}, "tags": ["a", "b"]},
            {"id": 2, "customer": {"name": "B", "address": {"city": "Y"}}, "tags": []}]
    ing = ingest_bytes(json.dumps(data).encode(), "orders.json")
    df = ing.primary
    assert {"customer_name", "customer_address_city", "tags"} <= set(df.columns)
    assert df["tags"].tolist() == ['["a", "b"]', "[]"] and any("nested lists" in w for w in ing.warnings)


@pytest.mark.parametrize("obj,n_rows,columns", [
    ({"meta": {"v": 1}, "data": [{"a": 1}, {"a": 2}, {"a": 3}]}, 3, {"a"}),  # records under a key
    ({"a": [1, 2], "b": [3, 4]}, 2, {"a", "b"}),  # column-oriented
    ({"x": {"v": 1}, "y": {"v": 2}}, 2, {"key_", "v"}),  # keyed objects ("key" is an SQL word: renamed)
    ({"a": 1, "b": "z"}, 1, {"a", "b"}),  # a single object
    ([1, 2, 3], 3, {"value"}),  # a list of scalars
])
def test_json_layouts(obj, n_rows, columns):
    df = ingest_bytes(json.dumps(obj).encode(), "x.json").primary
    assert len(df) == n_rows and set(df.columns) == columns


def test_json_lines_skip_bad_lines_and_json_files_may_hold_lines():
    ing = ingest_bytes(b'{"a": 1}\n{"a": 2}\nnot json\n\n{"a": 3}\n', "events.json")
    assert ing.primary["a"].tolist() == [1, 2, 3] and ing.details["json_layout"] == "lines"
    assert any("Skipped 1 malformed" in w for w in ing.warnings)


@pytest.mark.parametrize("data,message", [(b"[1, 2", "no JSON records"), (b"42", "object or a list")])
def test_unusable_json_is_rejected(data, message):
    with pytest.raises(IngestionError, match=message):
        ingest_bytes(data, "x.json")


# --------------------------------------------------------------------------- the whole call

def test_ingest_names_fingerprints_and_rejects_empty_input(tmp_path):
    ing = ingest_bytes(b"a,b\n1,2\n", "My Sales 2024.csv")
    assert ing.name == "my_sales_2024" and ing.source_format == "csv" and len(ing.fingerprint) == 64
    assert ingest_bytes(b"a,b\n1,2\n", "x.csv", name="Q1 data").name == "q1_data"
    with pytest.raises(IngestionError, match="empty"):
        ingest_bytes(b"", "x.csv")
    with pytest.raises(IngestionError, match="no rows"):
        ingest_bytes(b"a,b\n,\n,\n", "blank.csv")
    path = tmp_path / "file.csv"
    path.write_bytes(b"a\n1\n2\n")
    assert len(ingest_file(path).primary) == 2
    with pytest.raises(IngestionError, match="not found"):
        ingest_file(tmp_path / "missing.csv")
