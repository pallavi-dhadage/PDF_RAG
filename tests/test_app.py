import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import app as app_module


class PdfRagAppTests(unittest.TestCase):
    def setUp(self):
        self.client = app_module.app.test_client()
        self.client.testing = True

    def test_health(self):
        response = self.client.get('/health')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['status'], 'ok')

    def test_upload_requires_pdf(self):
        response = self.client.post('/upload', data={})
        self.assertEqual(response.status_code, 400)

    def test_settings_and_export(self):
        response = self.client.post('/settings', data={'llm_model': 'test-model', 'language': 'fr'})
        self.assertEqual(response.status_code, 200)
        export_response = self.client.get('/export_chat')
        self.assertEqual(export_response.status_code, 200)
        payload = export_response.get_json()
        self.assertIn('history', payload)

    def test_new_session(self):
        response = self.client.post('/new_session')
        self.assertEqual(response.status_code, 200)
        self.assertIn('session_id', response.get_json())


if __name__ == '__main__':
    unittest.main()
