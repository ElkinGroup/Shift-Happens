"""What the NMR and LC-MS viewers share above their plots: buttons drawn as line icons, the row of tools with their
keys and the words of Zoom and Pan's modes, and taking the whole screen. Each viewer keeps its own tooltips (ppm
there, minutes and m/z here); what a tool does to the mouse is its plot's view box."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QButtonGroup, QToolButton, QWidget

from ..theme import GAP, set_role
from .nmr_icons import line_icon

TOOL_KEYS = {Qt.Key.Key_Z: "zoom", Qt.Key.Key_P: "pan", Qt.Key.Key_S: "select", Qt.Key.Key_K: "pick",
             Qt.Key.Key_I: "integrate", Qt.Key.Key_M: "measure"}


def icon_button(text, tip, icon, checkable=False):
    """A button drawn as its icon alone; its name is said in the tooltip and kept as its text for screen readers."""
    button = set_role(QToolButton(), "tool")
    button.setText(text)
    button.setToolTip(f"{text}: {tip}")
    button.setIcon(line_icon(icon))
    button.setIconSize(QSize(18, 18))
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
    button.setCheckable(checkable)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)   # keys stay with the plot
    return button


def gap():
    """A gap between two groups of buttons in a row that wraps."""
    space = QWidget()
    space.setFixedSize(GAP, 1)
    return space


def tool_buttons(tools, parent):
    """One checkable button per tool of ``tools`` ((name, words, tip)), only one checked at a time: ``({name: button},
    the group)``. The group's ``idClicked`` gives the tool's place in ``tools``; a click on the checked button is sent
    too, which moves Zoom and Pan on to their next mode."""
    group, buttons = QButtonGroup(parent), {}
    for place, (tool, text, tip) in enumerate(tools):
        buttons[tool] = icon_button(text, tip, tool, checkable=True)
        group.addButton(buttons[tool], place)
    return buttons, group


def show_tool(buttons, tools, tool, zoom_mode, pan_axis):
    """Check the button of ``tool``; Zoom and Pan say their mode (``zoom_mode`` 0 across, 1 height, 2 box; ``pan_axis``
    None free, 0 across, 1 up) in their words, icon and tooltip."""
    for name, button in buttons.items():
        button.setChecked(name == tool)
    for name, words in (("zoom", ("Zoom", "Zoom height", "Zoom box")[zoom_mode]),
                        ("pan", {0: "Pan across", 1: "Pan up"}.get(pan_axis, "Pan"))):
        button = buttons[name]
        if button.text() != words:
            tip = next(tip for each, _, tip in tools if each == name)
            button.setText(words)
            button.setToolTip(f"{words}: {tip}")
            button.setIcon(line_icon(words.lower()))


class FullScreen:
    """For a viewer (a ``QWidget``): ``full_button`` and F11 give it the whole screen as a window of its own, Esc or F11
    put it back where it was. Call ``keep_full_screen`` once in ``__init__``.

    The viewer stays the child of its place in the window: as a window it is skipped by that layout, and dropping the
    flag puts it back in the same place, whatever holds it (a splitter, a dock, a layout).
    """

    def keep_full_screen(self, focus, title, what):
        """``focus``: the widget that takes the keys after each change; ``title``: the window's while it is full screen;
        ``what``: the tooltip's word for what is shown ("spectrum")."""
        self._windowed, self._full_focus, self._full_title, self._full_what = None, focus, title, what
        self.full_button = icon_button("Full screen", "", "full screen")
        self.full_button.clicked.connect(self.toggle_full_screen)
        f11 = QShortcut(QKeySequence(Qt.Key.Key_F11), self)
        f11.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        f11.activated.connect(self.toggle_full_screen)
        # In full screen Esc returns from wherever the keys are (a typed field too); otherwise the plot answers it.
        self._leave = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._leave.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._leave.setEnabled(False)
        self._leave.activated.connect(self.toggle_full_screen)
        self._say_full_screen()

    def toggle_full_screen(self):
        """Give the viewer the whole screen as a window of its own, or put it back where it was (F11, Esc)."""
        if self._windowed is None:
            self._windowed = self.windowFlags()
            if not self.isWindow():
                self.setWindowFlags(self._windowed | Qt.WindowType.Window)
            self.setWindowTitle(self._full_title)
            self.showFullScreen()
        else:
            flags, self._windowed = self._windowed, None
            self.showNormal()
            if not flags & Qt.WindowType.Window:
                self.setWindowFlags(flags)
                self.show()
        self._full_focus.setFocus()
        self._leave.setEnabled(self._windowed is not None)
        self._say_full_screen()

    def is_full_screen(self) -> bool:
        return self._windowed is not None

    def _say_full_screen(self):
        full = self._windowed is not None
        words = "Leave full screen" if full else "Full screen"
        self.full_button.setText(words)
        self.full_button.setToolTip(f"{words}: " + ("Back to the window. (Esc or F11)" if full else
                                                   f"Give the {self._full_what} the whole screen; Esc brings it back. (F11)"))
        self.full_button.setIcon(line_icon("leave full screen" if full else "full screen"))
