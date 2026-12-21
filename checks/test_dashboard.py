"""Exercise the dashboard screens and forecast/reveal state with Streamlit."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


class DashboardChecks(unittest.TestCase):
    def test_screens_and_replay_state(self):
        app = AppTest.from_file(str(APP), default_timeout=45).run()

        def assert_healthy():
            self.assertFalse(app.exception, [item.value for item in app.exception])
            self.assertFalse(app.error, [item.value for item in app.error])

        assert_healthy()
        app.sidebar.radio[0].set_value("Forecast one hour").run()
        assert_healthy()
        app.button[0].click().run()
        assert_healthy()
        self.assertIn("replay_result", app.session_state)
        app.button[1].click().run()
        assert_healthy()
        self.assertTrue(app.session_state["replay_revealed"])
        app.selectbox[1].set_value("bayesian").run()
        assert_healthy()
        self.assertNotIn("replay_result", app.session_state)
        self.assertNotIn("replay_revealed", app.session_state)
        app.button[0].click().run()
        assert_healthy()
        app.sidebar.radio[0].set_value("Compare models").run()
        assert_healthy()
        app.sidebar.radio[0].set_value("Inspect model behaviour").run()
        assert_healthy()
        app.selectbox[2].set_value("95%").run()
        assert_healthy()


if __name__ == "__main__":
    unittest.main()
