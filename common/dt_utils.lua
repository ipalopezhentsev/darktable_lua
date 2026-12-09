--[[
Shared darktable-Lua utilities for the auto_* plugins (auto_negadoctor,
auto_retouch).

These stateless XMP / binary-blob helpers were copy-pasted (byte-identical, bar a
stray log line) across the feature scripts. They are pure Lua
(string.pack/unpack, Lua 5.3+) with NO darktable API or feature state, so this
module is safe to `require` from any plugin and shared once via require's cache.

Usage (each feature, right after its `script_dir` is computed):
    package.path = package.path .. ";" .. script_dir .. "../common/?.lua"
    local dtu = require("dt_utils")
    ... dtu.generate_random_hex(8) ...

Mirrors how the Python side shares code in common/ — keep feature-specific logic
(module XML builders, the export/apply pipelines, registration) in each plugin.
]]

local M = {}

-- ===================================================================
-- Python interpreter resolution (uv-managed virtualenv)
-- ===================================================================

local function file_exists(path)
  local f = io.open(path, "r")
  if f then
    f:close()
    return true
  end
  return false
end

--[[
The Python side runs in the repo's uv-managed virtualenv at `<repo>/.venv`
(created by `uv sync`; see pyproject.toml). Returns the interpreter part of a
shell command — ALREADY QUOTED, so callers append their own ` -u "script" args`:

    local python_cmd = dtu.python_command(script_dir)
    local command = string.format('%s -u "%s"%s', python_cmd, python_script, file_args)

`script_dir` is the FEATURE directory (`<repo>/auto_negadoctor/`), so the repo
root is one level up. We call the venv interpreter DIRECTLY rather than going
through `uv run`: it needs no uv on darktable's PATH, does no per-invocation
lock/sync (which can touch the network), and adds no process in between. If the
venv isn't built yet we fall back to `uv run --project <repo>`, which creates and
syncs it on demand — that path DOES need uv on PATH.

Platform is probed by looking for the interpreter rather than asking darktable,
keeping this module free of the darktable API (see the module header).
]]
--[[
Wrap a command for `io.popen` / `os.execute` on WINDOWS.

Lua runs those through `cmd /c <command>`, and cmd mangles a command line whose
FIRST character is a quote: unless the line has exactly two quotes, it strips the
leading quote AND the last quote on the line (documented under `cmd /?`). Our
command starts with the quoted interpreter path and quotes every argument, so
    "C:\...\python.exe" -u "script.py" "a.tif" "b.tif"
reaches the shell as
    C:\...\python.exe" -u "script.py" "a.tif" "b.tif
and fails with "The system cannot find the path specified" — the export succeeds,
then Python never starts. Giving cmd ONE MORE surrounding quote pair leaves it a
pair to strip harmlessly.

Only for `cmd /c` strings: a leading quote is perfectly fine both in a POSIX
shell and inside a .bat file (batch does not apply the strip rule), so those call
sites must NOT use this. Windows is detected from Lua's own path separator, so
this stays free of the darktable API like the rest of the module.

`dsys.external_command` needs no wrapping — on Windows it already routes through
a generated batch file for exactly this reason.
]]
function M.shell_command(command)
  if package.config:sub(1, 1) == "\\" then
    return '"' .. command .. '"'
  end
  return command
end

function M.python_command(script_dir)
  local root = script_dir .. ".."
  local candidates = {
    root .. "/.venv/Scripts/python.exe",  -- Windows
    root .. "/.venv/bin/python",          -- Linux / macOS
  }
  for i = 1, #candidates do
    if file_exists(candidates[i]) then
      return '"' .. candidates[i] .. '"'
    end
  end
  return 'uv run --project "' .. root .. '" python'
end

--[[
Append launch diagnostics to `log_file` after a Python run failed: what the venv
interpreter, the base interpreter named in pyvenv.cfg (`home`), and the child
process environment look like FROM INSIDE darktable. Written because a uv venv
launcher failure ("uv trampoline failed to spawn Python child process") did not
reproduce from an outside shell with darktable's own environment block.
]]
function M.append_launch_diagnostics(log_file, script_dir)
  local log = io.open(log_file, "a")
  if not log then return end
  local function run(label, cmd)
    log:write("---- DIAG " .. label .. ": " .. cmd .. "\n")
    local p = io.popen(M.shell_command(cmd .. " 2>&1"))
    if p then
      log:write(p:read("*a") or "")
      local ok, why, code = p:close()
      log:write(string.format("[exit ok=%s %s %s]\n", tostring(ok), tostring(why), tostring(code)))
    else
      log:write("[io.popen returned nil]\n")
    end
  end
  local root = script_dir .. ".."
  log:write("---- DIAG script_dir: " .. script_dir .. "\n")
  local cfg = io.open(root .. "/.venv/pyvenv.cfg", "r")
  local home = nil
  if cfg then
    local text = cfg:read("*a")
    cfg:close()
    log:write("---- DIAG pyvenv.cfg:\n" .. text .. "\n")
    home = text:match("home%s*=%s*([^\r\n]+)")
  end
  run("venv python", M.python_command(script_dir) .. ' -c "import sys; print(sys.executable)"')
  if home then
    run("base python", '"' .. home .. '\\python.exe" -c "import sys; print(sys.executable)"')
    run("base dir", 'dir "' .. home .. '"')
  end
  run("cd", "cd")
  run("set", "set")
  log:close()
end

-- A random lowercase-hex string of `length` nibbles (darktable mask / module ids).
function M.generate_random_hex(length)
  local hex = ""
  for i = 1, length do
    hex = hex .. string.format("%x", math.random(0, 15))
  end
  return hex
end

-- darktable stores timestamps as microseconds since 0001-01-01 (proleptic).
function M.generate_darktable_timestamp()
  return (os.time() + 62135596800) * 1000000
end

-- Highest darktable:num="N" across an XMP's history items (-1 if none).
function M.find_max_history_num(xmp_content)
  local max_num = -1
  for num_str in xmp_content:gmatch('darktable:num="(%d+)"') do
    local num = tonumber(num_str)
    if num and num > max_num then
      max_num = num
    end
  end
  return max_num
end

-- 32-bit float -> little-endian hex (darktable params blobs).
function M.float_to_le_hex(value)
  local packed = string.pack("<f", value)
  return (packed:gsub(".", function(c) return string.format("%02x", string.byte(c)) end))
end

-- Inverse of float_to_le_hex: little-endian hex -> 32-bit float.
function M.le_hex_to_float(hex_str)
  local bytes = {}
  for i = 1, #hex_str, 2 do
    bytes[#bytes + 1] = string.char(tonumber(hex_str:sub(i, i + 1), 16))
  end
  return string.unpack("<f", table.concat(bytes))
end

-- Write `source_paths.txt` (a `stem|/full/source/path` manifest) into `export_dir`,
-- so a temp export folder records where its frames came from and downstream tools
-- (e.g. calibration GT) can key on the full source path instead of the collision-
-- prone stem. `source_paths` is a {safe_name = src_path} table. Returns true on
-- success, false if the file couldn't be opened (caller logs — this stays
-- dependency-free of the feature's dlog).
function M.write_source_paths(export_dir, source_paths)
  local sf = io.open(export_dir .. "/source_paths.txt", "w")
  if not sf then
    return false
  end
  for safe_name, src_path in pairs(source_paths) do
    sf:write(string.format("%s|%s\n", safe_name, src_path))
  end
  sf:close()
  return true
end

--[[
Start `command` (a full shell command line, e.g. python_command(..) .. ' "x.py"')
in the BACKGROUND, without blocking darktable and without a console window, with
stdout+stderr going to `log_file`. `scratch_dir` (must exist) receives the
launcher files. Windows: a .bat (runs the command; a leading quote is fine in
batch) started HIDDEN and un-awaited by a .vbs via wscript. Elsewhere: `&`.
Returns true when the launcher was started.
]]
function M.launch_detached(command, scratch_dir, log_file)
  if package.config:sub(1, 1) == "\\" then
    local bat = scratch_dir .. "/launch.bat"
    local f = io.open(bat, "w")
    if not f then return false end
    f:write(command .. ' > "' .. log_file .. '" 2>&1\n')
    f:close()
    local vbs = scratch_dir .. "/launch.vbs"
    local fv = io.open(vbs, "w")
    if not fv then return false end
    fv:write('Set WshShell = CreateObject("WScript.Shell")\n')
    -- window style 0 = hidden, False = don't wait
    fv:write('WshShell.Run Chr(34) & "' .. bat .. '" & Chr(34), 0, False\n')
    fv:close()
    os.execute('wscript "' .. vbs .. '"')
    return true
  end
  os.execute(command .. ' > "' .. log_file .. '" 2>&1 &')
  return true
end

-- Read a `key|value` per-line file (source_paths.txt, export_fingerprints.txt,
-- the export index) into a table. Missing file -> empty table.
function M.read_kv_file(path)
  local out = {}
  local f = io.open(path, "r")
  if not f then
    return out
  end
  for line in f:lines() do
    local k, v = line:match("^(.-)|(.*)$")
    if k and k ~= "" then
      out[k] = v
    end
  end
  f:close()
  return out
end

M.file_exists = file_exists

--[[
Keep masks_history in step with a history rewrite that REMOVED entries and
renumbered the rest. Its rows (the drawn forms: retouch brushes, drawn masks)
are snapshots keyed by the history step they belong to — darktable:mask_num =
that step's darktable:num — and darktable attaches each row to the step with
that number when it loads the history; a row whose number names no step is
DROPPED. So without this, removing entries below a retouch step left its forms
pointing at a step that no longer exists, and the retouch silently healed
nothing (seen 2026-12-09: AutoNegadoctor_Remove after an AutoRetouch apply).

`new_num_of` = { [old num] = new num } of the surviving steps, `removed` =
{ [old num] = true } of the removed ones. A row of a removed step goes with it
(a snapshot of a step that no longer happened); a row of a surviving step takes
its new number; a row naming no step at all (left by an older rewrite) is kept
as it is. An emptied list becomes darktable's self-closing <rdf:Seq/>.
Returns the new content, the rows renumbered and the rows dropped.
]]
function M.renumber_masks_history(xmp_content, new_num_of, removed)
  local s, e = xmp_content:find("<darktable:masks_history>.-</darktable:masks_history>")
  if not s then return xmp_content, 0, 0 end
  local moved, dropped = 0, 0
  local section = xmp_content:sub(s, e):gsub("(%s*)(<rdf:li.-/>)", function(ws, li)
    local m = tonumber(li:match('darktable:mask_num="(%d+)"') or "")
    if not m then return nil end                   -- not a form row: keep
    if removed[m] then
      dropped = dropped + 1
      return ""
    end
    local n = new_num_of[m]
    if n and n ~= m then
      moved = moved + 1
      return ws .. (li:gsub('darktable:mask_num="%d+"',
        string.format('darktable:mask_num="%d"', n), 1))
    end
    return nil
  end)
  if not section:find("<rdf:li", 1, true) then
    section = section:gsub("<rdf:Seq>%s*</rdf:Seq>", "<rdf:Seq/>")
  end
  return xmp_content:sub(1, s - 1) .. section .. xmp_content:sub(e + 1), moved, dropped
end

-- ===================================================================
-- Export reuse: pipeline fingerprints + a source->export-dir index
-- ===================================================================

-- 64-bit FNV-1a of a string, as 16 hex chars. Lua 5.4 integers wrap mod 2^64,
-- which is exactly FNV's arithmetic. Not cryptographic — change detection only.
function M.fnv1a64_hex(s)
  local h = -3750763034362895579          -- 0xcbf29ce484222325 as signed int64
  local prime = 1099511628211             -- 0x100000001b3
  for i = 1, #s do
    h = (h ~ s:byte(i)) * prime
  end
  return string.format("%016x", h)
end

--[[
A deterministic signature of the darktable PIPELINE an XMP describes, i.e. of what
an export of that image would render — so two runs can tell whether a previous
export is still valid. For every module instance (operation + multi_priority) the
EFFECTIVE history entry is the highest-num one below history_end; the signature
concatenates, per instance, its enabled flag, modversion, params and blend params,
sorted, plus the masks_history block (retouch/drawn masks live there). Instances
whose operation is in `excluded_ops` (a set) are left out — e.g. the modules a
caller disables for its own analysis export. Timestamps / history hashes / the
history_end number itself are NOT part of it, so writing an unrelated new history
item (excluded op) keeps the signature stable.

`opts.masks = false` leaves the masks_history block out: needed when an EXCLUDED
module draws masks (retouch) — its forms land in the same cumulative masks
snapshots, so including them would change the signature on every apply. The gap:
re-shaping a drawn mask of ANOTHER module then goes unnoticed (its blend params,
which reference the mask, are still covered).
]]
function M.pipeline_signature(xmp_content, excluded_ops, opts)
  excluded_ops = excluded_ops or {}
  opts = opts or {}
  local history_end = tonumber(xmp_content:match('darktable:history_end="(%d+)"')) or 1e9
  local latest = {}
  local hist = xmp_content:match("<darktable:history>(.-)</darktable:history>") or ""
  for li in hist:gmatch("<rdf:li.-/>") do
    local op = li:match('darktable:operation="([^"]+)"')
    local num = tonumber(li:match('darktable:num="(%d+)"') or "")
    if op and num and num < history_end and not excluded_ops[op] then
      local key = op .. "#" .. (li:match('darktable:multi_priority="(%d+)"') or "0")
      if not latest[key] or num > latest[key].num then
        latest[key] = { num = num, text = li }
      end
    end
  end
  local parts = {}
  for key, e in pairs(latest) do
    local t = e.text
    parts[#parts + 1] = table.concat({
      key,
      t:match('darktable:enabled="(%d)"') or "",
      t:match('darktable:modversion="(%d+)"') or "",
      t:match('darktable:params="([^"]*)"') or "",
      t:match('darktable:blendop_version="(%d+)"') or "",
      t:match('darktable:blendop_params="([^"]*)"') or "",
    }, "|")
  end
  table.sort(parts)
  if opts.masks == false then
    return table.concat(parts, "\n")
  end
  local masks = xmp_content:match("<darktable:masks_history>(.-)</darktable:masks_history>") or ""
  return table.concat(parts, "\n") .. "\n#masks\n" .. masks
end

--[[
Export reuse, shared by the plugins. `frames` is a list of
  { stem = <safe file stem>, src = <full source raw path>, fp = <fingerprint|nil> }
for the CURRENT selection; `ext` is the exported file extension (".tif"/".jpg").

find_reusable_export returns the kept export dir that can be reused, or nil plus
a reason: every frame must map (via the index) to the SAME dir, that dir must
hold EXACTLY this set of frames (roll-wide analyses over another set differ),
every exported file must still exist and every fingerprint must match what the
dir's export_fingerprints.txt recorded.
]]
function M.find_reusable_export(index_path, frames, ext)
  if #frames == 0 then return nil, "empty selection" end
  local index = M.read_kv_file(index_path)
  local dir = nil
  for i = 1, #frames do
    local d = index[frames[i].src]
    if not d then return nil, "no previous export of " .. frames[i].stem end
    if dir and d ~= dir then return nil, "frames come from different exports" end
    dir = d
  end
  local manifest = M.read_kv_file(dir .. "/source_paths.txt")
  local stored = M.read_kv_file(dir .. "/export_fingerprints.txt")
  local n = 0
  for k, v in pairs(manifest) do n = n + 1 end
  if n ~= #frames then return nil, "previous export holds a different set of frames" end
  for i = 1, #frames do
    local f = frames[i]
    if manifest[f.stem] ~= f.src then return nil, "frame set differs (" .. f.stem .. ")" end
    if not file_exists(dir .. "/" .. f.stem .. ext) then
      return nil, "exported file missing: " .. f.stem .. ext
    end
    if not f.fp or stored[f.stem] ~= f.fp then
      return nil, "edits changed since the previous export: " .. f.stem
    end
  end
  return dir, nil
end

-- After a FRESH export (source_paths.txt already written): record each frame's
-- fingerprint in the dir and point the index at it. Returns true on success.
function M.record_export(index_path, export_dir, frames)
  local f = io.open(export_dir .. "/export_fingerprints.txt", "w")
  if not f then return false end
  local indexed = {}
  for i = 1, #frames do
    local fr = frames[i]
    if fr.fp then
      f:write(fr.stem .. "|" .. fr.fp .. "\n")
      indexed[fr.src] = export_dir
    end
  end
  f:close()
  return M.update_export_index(index_path, indexed)
end

-- Read the export index (`source_path|export_dir` lines) -> {src = dir}.
function M.read_export_index(index_path)
  return M.read_kv_file(index_path)
end

-- Merge {src = dir} into the export index, dropping entries whose export dir no
-- longer exists (deleted temp folders), and rewrite it.
function M.update_export_index(index_path, src_to_dir)
  local index = M.read_kv_file(index_path)
  for src, dir in pairs(src_to_dir) do
    index[src] = dir
  end
  local f = io.open(index_path, "w")
  if not f then
    return false
  end
  for src, dir in pairs(index) do
    if file_exists(dir .. "/source_paths.txt") then
      f:write(src .. "|" .. dir .. "\n")
    end
  end
  f:close()
  return true
end

return M
