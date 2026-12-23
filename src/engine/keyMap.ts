// Exact Quake 1 key constants from WinQuake/keys.h
export const K_TAB = 9;
export const K_ENTER = 13;
export const K_ESCAPE = 27;
export const K_SPACE = 32;
export const K_BACKSPACE = 127;
export const K_UPARROW = 128;
export const K_DOWNARROW = 129;
export const K_LEFTARROW = 130;
export const K_RIGHTARROW = 131;
export const K_ALT = 132;
export const K_CTRL = 133;
export const K_SHIFT = 134;
export const K_F1 = 135;
export const K_F2 = 136;
export const K_F3 = 137;
export const K_F4 = 138;
export const K_F5 = 139;
export const K_F6 = 140;
export const K_F7 = 141;
export const K_F8 = 142;
export const K_F9 = 143;
export const K_F10 = 144;
export const K_F11 = 145;
export const K_F12 = 146;
export const K_INS = 147;
export const K_DEL = 148;
export const K_PGDN = 149;
export const K_PGUP = 150;
export const K_HOME = 151;
export const K_END = 152;
export const K_PAUSE = 255;

export const K_MOUSE1 = 200;
export const K_MOUSE2 = 201;
export const K_MOUSE3 = 202;
export const K_MWHEELUP = 239;
export const K_MWHEELDOWN = 240;

const CODE_MAP: Record<string, number> = {
  Tab: K_TAB,
  Enter: K_ENTER,
  NumpadEnter: K_ENTER,
  Escape: K_ESCAPE,
  Space: K_SPACE,
  Backspace: K_BACKSPACE,
  ArrowUp: K_UPARROW,
  ArrowDown: K_DOWNARROW,
  ArrowLeft: K_LEFTARROW,
  ArrowRight: K_RIGHTARROW,
  AltLeft: K_ALT,
  AltRight: K_ALT,
  ControlLeft: K_CTRL,
  ControlRight: K_CTRL,
  ShiftLeft: K_SHIFT,
  ShiftRight: K_SHIFT,
  F1: K_F1,
  F2: K_F2,
  F3: K_F3,
  F4: K_F4,
  F5: K_F5,
  F6: K_F6,
  F7: K_F7,
  F8: K_F8,
  F9: K_F9,
  F10: K_F10,
  F11: K_F11,
  F12: K_F12,
  Insert: K_INS,
  Delete: K_DEL,
  PageDown: K_PGDN,
  PageUp: K_PGUP,
  Home: K_HOME,
  End: K_END,
  Pause: K_PAUSE,
  Backquote: 96, // ` / ~ toggles console
  Minus: 45,
  Equal: 61,
  BracketLeft: 91,
  BracketRight: 93,
  Backslash: 92,
  Semicolon: 59,
  Quote: 39,
  Comma: 44,
  Period: 46,
  Slash: 47,
};

export function domEventToQuakeKey(e: KeyboardEvent, inConsoleOrMessage: boolean): number | null {
  if (CODE_MAP[e.code] !== undefined) {
    // Allow shifted symbols when typing in console (e.g. _, +, ", ?)
    if (inConsoleOrMessage && e.key.length === 1) {
      const ch = e.key.charCodeAt(0);
      if (ch >= 32 && ch < 127) return ch;
    }
    return CODE_MAP[e.code];
  }
  if (e.code.startsWith('Key') && e.code.length === 4) {
    if (inConsoleOrMessage && e.key.length === 1) {
      return e.key.charCodeAt(0);
    }
    return e.code.charCodeAt(3) + 32; // lowercase ASCII 'a'..'z'
  }
  if (e.code.startsWith('Digit') && e.code.length === 6) {
    if (inConsoleOrMessage && e.key.length === 1) {
      return e.key.charCodeAt(0);
    }
    return e.code.charCodeAt(5); // '0'..'9'
  }
  if (e.key.length === 1) {
    const ch = e.key.toLowerCase().charCodeAt(0);
    if (ch >= 32 && ch < 127) return ch;
  }
  return null;
}
