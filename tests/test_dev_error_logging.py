import io
import logging
import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.core.logging import configure_logging, get_logger, log_exception
from app.core.services import get_vector_store_service
from app.main import app


class DevErrorLoggingTests(unittest.TestCase):

    def _capture_app_logs(self):
        stream = io.StringIO()
        app_logger = configure_logging()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(
            logging.Formatter("%(levelname)s | %(name)s | %(message)s")
        )
        app_logger.addHandler(handler)
        return stream, app_logger, handler

    def test_log_exception_includes_traceback_in_development(self):
        stream, app_logger, handler = self._capture_app_logs()
        try:
            test_logger = get_logger("tests.dev_logging")
            try:
                raise RuntimeError("boom in dev")
            except RuntimeError as exc:
                captured_exc = exc

            with patch.dict(os.environ, {"APP_ENV": "development"}, clear=False):
                log_exception(
                    test_logger,
                    "Operation failed for id=%s",
                    captured_exc,
                    42,
                )
        finally:
            app_logger.removeHandler(handler)

        output = stream.getvalue()
        self.assertIn("Operation failed for id=42: boom in dev", output)
        self.assertIn("Traceback (most recent call last):", output)
        self.assertIn("RuntimeError: boom in dev", output)

    def test_log_exception_omits_traceback_in_production(self):
        stream, app_logger, handler = self._capture_app_logs()
        try:
            test_logger = get_logger("tests.prod_logging")
            try:
                raise RuntimeError("boom in prod")
            except RuntimeError as exc:
                captured_exc = exc

            with patch.dict(os.environ, {"APP_ENV": "production"}, clear=False):
                log_exception(
                    test_logger,
                    "Operation failed for id=%s",
                    captured_exc,
                    99,
                )
        finally:
            app_logger.removeHandler(handler)

        output = stream.getvalue()
        self.assertIn("Operation failed for id=99: boom in prod", output)
        self.assertNotIn("Traceback (most recent call last):", output)

    def test_search_route_logs_traceback_and_returns_generic_500(self):
        mock_vs = MagicMock()
        mock_vs.search_chunks.side_effect = RuntimeError("chroma crashed")
        app.dependency_overrides[get_vector_store_service] = lambda: mock_vs

        stream, app_logger, handler = self._capture_app_logs()
        try:
            with (
                patch.dict(os.environ, {"APP_ENV": "development"}, clear=False),
                TestClient(app) as client,
            ):
                response = client.post(
                    "/api/v1/search/",
                    params={"query": "test query", "k": 3},
                )
        finally:
            app.dependency_overrides.clear()
            app_logger.removeHandler(handler)

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "Document search failed"})

        output = stream.getvalue()
        self.assertIn(
            "Document search failed for query='test query': chroma crashed",
            output,
        )
        self.assertIn("Traceback (most recent call last):", output)
        self.assertIn("RuntimeError: chroma crashed", output)


if __name__ == "__main__":
    unittest.main()
