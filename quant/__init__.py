"""Quant engine for the dashboard.

All heavy math lives here, cleanly separated from the Streamlit UI so the
package can later be re-fronted by an API server or wired into an
Anthropic-powered agent without touching the models.
"""

__version__ = "1.0.0"
