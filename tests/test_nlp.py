import unittest

from src.nlp.text import ProductText, clean_text


class ProductTextTests(unittest.TestCase):
    def test_clean_text_removes_html_and_normalizes_unicode(self):
        raw = "<style>ignored</style><p> Cafe\u0301&nbsp;ＦＲ </p><script>hidden</script>USB &amp; HDMI"

        self.assertEqual(clean_text(raw), "Café FR USB & HDMI")

    def test_empty_description_keeps_only_the_title(self):
        for description in (None, "", "<p> &nbsp; </p>"):
            with self.subTest(description=description):
                text = ProductText("Switch Lite", clean_text(description))
                self.assertEqual(text.combined, "Switch Lite")
