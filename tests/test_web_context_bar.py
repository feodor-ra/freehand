"""The context bar under the input: how full the model's context is, as the CLI's footer shows it; no model APIs."""
from __future__ import annotations

import test_web_timeline as timeline
from freehand import session

page = timeline.page


def test_context_bar_shows_the_share_of_the_window_in_use(page):
    page.eval("setState({busy: false, project: null, context_share: 0.37, context_tokens: 37000, "
              "context_window: 100000})")
    bar = "document.querySelector('#hint #context')"
    assert page.eval(f"{bar}.hidden") is False
    assert page.eval(f"{bar}.querySelector('.fill').style.width") == "37%"
    assert page.eval(f"{bar}.querySelector('.pct').textContent") == "37%"
    assert page.eval(f"{bar}.title").startswith("37.0K of 100K tokens in context")
    # the logo's colours spread along the fill, flowing slowly: read as a spectrum even when little is in use
    fill_ = "document.querySelector('#hint #context .fill')"
    fill = f"getComputedStyle({fill_})"
    page.call("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-reduced-motion", "value": ""}]})
    assert page.eval(f"{fill}.animationName") == "context-flow"
    assert page.eval(f"{fill}.backgroundImage").startswith("linear-gradient(")
    # twice the fill's width, the spectrum there and back; one loop shifts by the whole gradient (0 to 200%), so
    # it ends where it began and the colours travel without a seam
    assert page.eval(f"{fill}.backgroundSize") == "200% 100%"
    assert page.eval(f"{fill}.animationIterationCount") == "infinite"
    page.eval(f"{fill_}.getAnimations().forEach(function (a) {{ a.pause(); a.currentTime = 0; }})")
    at0 = page.eval(f"getComputedStyle({fill_}).backgroundPosition")
    page.eval(f"{fill_}.getAnimations().forEach(function (a) {{ a.currentTime = a.effect.getComputedTiming().duration"
              " - 1; })")
    at_end = page.eval(f"getComputedStyle({fill_}).backgroundPosition")
    assert at0 == "0% 0px" and at_end.startswith("199.9"), (at0, at_end)       # the loop closes on where it began
    paint = page.eval(f"{fill}.backgroundImage")
    assert "rgb(255, 196, 46)" in paint and "rgb(34, 195, 243)" in paint    # the spectrum's two ends
    assert page.eval("document.querySelector('#hint #context .track').getBoundingClientRect().width") >= 180
    # and still for those who ask the page not to move; the colours stay
    page.call("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-reduced-motion", "value": "reduce"}]})
    assert page.eval(f"{fill}.animationName") == "none"
    assert page.eval(f"{fill}.backgroundImage") == paint
    page.eval("setState({busy: false, project: null, context_share: 0.82, context_tokens: 82000, "
              "context_window: 100000})")
    assert page.eval(f"{bar}.querySelector('.fill').style.width") == "82%"
    assert page.eval(f"{bar}.querySelector('.pct').textContent") == "82%"
    page.eval("setState(null)")
    assert page.eval(f"{bar}.hidden") is True


def test_context_bar_is_hidden_without_a_window_or_before_the_first_request(page):
    page.eval("setState({busy: false, project: null, context_share: null, context_tokens: 0, "
              "context_window: 100000})")
    assert page.eval("document.querySelector('#hint #context').hidden") is True
    page.eval("setState({busy: false, project: null, context_share: 0.5, context_tokens: 5000, "
              "context_window: null})")
    assert page.eval("document.querySelector('#hint #context').hidden") is True
    page.eval("setState(null)")


def test_context_bar_opens_the_context_drawer_and_takes_a_while_to_flow(page, tmp_path):
    # a bar that draws the eye all day is a bar people hide: one slow pass of the colours along it
    page.eval("setState({busy: false, project: null, context_share: 0.37, context_tokens: 37000, "
              "context_window: 100000})")
    page.call("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-reduced-motion", "value": ""}]})
    page.wait_for("document.querySelector('#hint #context .fill').getAnimations().length > 0")
    duration = page.eval("document.querySelector('#hint #context .fill').getAnimations()[0].effect.getComputedTiming()"
                           ".duration")
    assert float(duration) >= 12000
    # with no session there is nothing to look inside, and the bar says so as the menu item does
    page.eval("document.querySelector('#hint #context').click()")
    page.wait_for("$('toasts').textContent.includes('No session yet')")
    page.wait_for("!$('toasts').textContent")
    # in a session, the bar is the command: the model's context opens, and the bar is a button for the keyboard
    session.set_trust(tmp_path, True)
    sid = page.eval("api('/api/sessions', {cwd: %r}).then(made => made.id)" % str(tmp_path))
    page.eval(f"location.hash = {sid!r}")
    page.wait_for(f"view.session === {sid!r} && Boolean(view.state)")
    bar = page.eval("(() => {const b = document.querySelector('#hint #context');"
                    " return [b.tagName, b.type, getComputedStyle(b).cursor]})()")
    assert bar == ["BUTTON", "button", "pointer"]     # type=button: inside the composer, submit would send
    page.eval("document.querySelector('#hint #context').click()")
    page.wait_for("view.drawer === 'context' && !$('drawer').hidden")
    assert page.eval("$('drawer-title').textContent") == "The model's context"
    page.eval("closeDrawer?.(); $('drawer-close').click()")
    page.wait_for("view.drawer !== 'context'")
