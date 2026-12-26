import unittest
from types import SimpleNamespace
from chat_utils import clean_document_stream, useful_answer_stream, earlier_chat_question, chat_markdown

class ChatHelpers(unittest.TestCase):
    def test_document_marker_split_at_every_boundary(self):
        text = "[[FROM_DOCUMENT]]Supported answer"
        for split in range(len(text) + 1):
            with self.subTest(split=split):
                used = [False]
                self.assertEqual(''.join(clean_document_stream(iter([text[:split], text[split:]]), used)), 'Supported answer')
                self.assertTrue(used[0])

    def test_not_found_marker_does_not_claim_document_support(self):
        used = [True]
        result = ''.join(clean_document_stream(iter(['  [[NOT_', 'FOUND]]', 'Not in the document']), used))
        self.assertEqual(result, 'Not in the document')
        self.assertFalse(used[0])

    def test_unmarked_answer_is_not_lost(self):
        used = [False]
        self.assertEqual(''.join(clean_document_stream(iter(['Hello ', 'world']), used)), 'Hello world')

    def test_empty_stream(self):
        self.assertEqual(''.join(clean_document_stream(iter([]), [False])), '')

    def test_short_unknown_answer_gets_helpful_message(self):
        result = ''.join(useful_answer_stream(iter(["I don", "'t know."])))
        self.assertIn("can't verify", result)

    def test_longer_answer_is_preserved(self):
        answer = "I don't know why, but the document lists three events."
        self.assertEqual(''.join(useful_answer_stream(iter([answer[:7], answer[7:]]))), answer)

    def test_history_detection(self):
        self.assertTrue(earlier_chat_question('What did I ask earlier?'))
        self.assertFalse(earlier_chat_question('Explain database indexes.'))

    def test_export_includes_sources(self):
        source = SimpleNamespace(metadata={'source': 'sample.txt', 'page': 0})
        result = chat_markdown([
            {'role': 'user', 'content': 'Summarize', 'files': ['sample.txt']},
            {'role': 'assistant', 'content': 'Summary', 'model': 'test-model', 'duration': 0.25, 'sources': [source]},
        ])
        self.assertIn('Attachments: sample.txt', result)
        self.assertIn('Source: sample.txt, page 1', result)
        self.assertIn('test-model', result)

if __name__ == '__main__':
    unittest.main()
