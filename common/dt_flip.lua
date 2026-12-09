--[[
Orientation (darktable's flip module) in an XMP — pure Lua, NO darktable API,
so auto_negadoctor/tests/test_orientation.py runs it through darktable's own
lua54.dll. Shared: auto_negadoctor reads, neutralizes and writes flip entries
with it; auto_retouch reads the orientation darktable shows (state(xmp).now)
to map its dust masks. The Python twin (the code algebra, EXIF, the maps) is
common/orientation.py.

darktable's flip params are one int32: an orientation code (bit 1 FLIP_Y, 2
FLIP_X, 4 SWAP_XY; 5 = turned 90° clockwise, 6 = counter-clockwise, 3 = 180°;
-1 = "autodetect" = the image's EXIF orientation). The LATEST flip history entry
below history_end is the module's whole state (a disabled one = no orientation:
code 0); no flip entry at all = darktable's default, autodetect.

Entries auto_negadoctor writes carry multi_name MARKER. The frame's BASE
orientation is the one in effect before the FIRST such entry: the analysis
export is always taken there (neutralize — a turned frame is analysed unturned,
like the rest of the roll), and Remove strips the marked entries (back to it).
]]

local M = {}

M.MARKER = "auto_negadoctor"
M.AUTODETECT = -1
M.BLENDOP = "gz11eJxjYIAACQYYOOHEgAZY0QWAgBGLGANDgz0Ej1Q+dcF/IADRAGpyHQU="

-- int32 little-endian params hex -> code (nil when malformed)
function M.code_of_params(hex)
  if type(hex) ~= "string" or not hex:match("^%x%x%x%x%x%x%x%x") then return nil end
  local v = 0
  for i = 4, 1, -1 do
    v = v * 256 + tonumber(hex:sub(2 * i - 1, 2 * i), 16)
  end
  if v >= 2147483648 then v = v - 4294967296 end
  return math.tointeger(v)
end

-- code -> int32 little-endian params hex
function M.params_hex(code)
  local v = math.tointeger(code)
  if v < 0 then v = v + 4294967296 end
  return string.format("%02x%02x%02x%02x", v & 255, (v >> 8) & 255,
                       (v >> 16) & 255, (v >> 24) & 255)
end

local function attr(text, name)
  return text:match('darktable:' .. name .. '="([^"]*)"')
end

-- True for a history entry auto_negadoctor wrote (a marked flip entry).
function M.is_marked(entry_text)
  return attr(entry_text, "operation") == "flip"
     and attr(entry_text, "multi_name") == M.MARKER
end

-- The flip entries below history_end, in num order:
-- { s, e, text, num, enabled, params, marked }
function M.entries(xmp)
  local history_end = tonumber(xmp:match('darktable:history_end="(%d+)"')) or 1e9
  local hs = xmp:find("<darktable:history>", 1, true)
  local he = xmp:find("</darktable:history>", 1, true)
  local out = {}
  if not hs or not he then return out end
  local init = hs
  while true do
    local s, e = xmp:find("<rdf:li.-/>", init)
    if not s or s > he then break end
    local text = xmp:sub(s, e)
    local num = tonumber(attr(text, "num") or "")
    if attr(text, "operation") == "flip" and num and num < history_end then
      out[#out + 1] = { s = s, e = e, text = text, num = num,
                        enabled = attr(text, "enabled") == "1",
                        params = attr(text, "params") or "",
                        marked = M.is_marked(text) }
    end
    init = e + 1
  end
  table.sort(out, function(a, b) return a.num < b.num end)
  return out
end

local function effective(list, upto)
  local en = list[upto]
  if not en then return M.AUTODETECT end      -- darktable's default flip
  if not en.enabled then return 0 end         -- module off: no orientation
  return M.code_of_params(en.params) or M.AUTODETECT
end

local function first_marked(list)
  for i, en in ipairs(list) do
    if en.marked then return i end
  end
  return nil
end

-- { base = code, now = code, marked = bool }: the orientation before our first
-- marked entry (= now when there is none) and the one darktable shows.
function M.state(xmp)
  local list = M.entries(xmp)
  local first = first_marked(list)
  local now = effective(list, #list)
  return { base = first and effective(list, first - 1) or now, now = now,
           marked = first ~= nil }
end

-- A copy of `xmp` whose flip entries from our first marked one on are set to
-- the base entry's state (params, enabled, modversion, blendop), so darktable
-- shows the BASE orientation; (xmp, false) when nothing is marked.
function M.neutralize(xmp)
  local list = M.entries(xmp)
  local first = first_marked(list)
  if not first then return xmp, false end
  local ref = list[first - 1]
  local repl = {}
  if ref then
    for i, name in ipairs({ "enabled", "modversion", "params",
                            "blendop_version", "blendop_params" }) do
      repl[name] = attr(ref.text, name)
    end
  else
    repl = { enabled = "1", params = M.params_hex(M.AUTODETECT) }
  end
  local targets = {}
  for i = first, #list do targets[#targets + 1] = list[i] end
  table.sort(targets, function(a, b) return a.s > b.s end)   -- splice from the end
  for i, en in ipairs(targets) do
    local text = en.text
    for name, val in pairs(repl) do
      if val then
        text = text:gsub('darktable:' .. name .. '="[^"]*"',
                         function() return 'darktable:' .. name .. '="' .. val .. '"' end, 1)
      end
    end
    xmp = xmp:sub(1, en.s - 1) .. text .. xmp:sub(en.e + 1)
  end
  return xmp, true
end

-- A marked flip history entry (darktable:num = num) setting orientation `code`.
function M.entry_xml(num, code)
  return string.format([[     <rdf:li
      darktable:num="%d"
      darktable:operation="flip"
      darktable:enabled="1"
      darktable:modversion="2"
      darktable:params="%s"
      darktable:multi_name="%s"
      darktable:multi_name_hand_edited="1"
      darktable:multi_priority="0"
      darktable:blendop_version="14"
      darktable:blendop_params="%s"/>]], num, M.params_hex(code), M.MARKER, M.BLENDOP)
end

return M
