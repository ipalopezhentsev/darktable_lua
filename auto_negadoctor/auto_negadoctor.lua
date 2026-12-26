--[[
Auto Negadoctor Plugin for Darktable

  Automates color-negative inversion for DSLR-scanned film rolls:
  exports the selected (uninverted) frames, runs auto_negadoctor.py which
  finds the roll-wide film base (exposure-compensated via EXIF) and derives
  full negadoctor parameters per frame, then writes a negadoctor history
  entry into each frame's XMP sidecar.

  The export is 16-bit TIFF in linear Rec2020: the orange film base is out
  of the sRGB gamut, so an sRGB export would clip its red channel and ruin
  the film-base color measurement. The export color profile preferences are
  temporarily overridden and restored afterwards.

  darktable is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.
]]

local dt = require "darktable"
local du = require "lib/dtutils"
local df = require "lib/dtutils.file"
local dlog = require "lib/dtutils.log"
local gettext = dt.gettext.gettext

-- Script directory (for finding auto_negadoctor.py)
local script_dir = debug.getinfo(1).source:match("@?(.*[/\\])")

-- Shared darktable-Lua utilities (common/dt_utils.lua) — stateless XMP/binary
-- helpers shared by all three auto_* plugins.
package.path = package.path .. ";" .. script_dir .. "../common/?.lua"
local dtu = require("dt_utils")
-- common/dt_flip.lua = the flip module's orientation entries in an XMP (shared
-- with auto_retouch; tested through darktable's lua54.dll by
-- tests/test_orientation.py).
local nflip = require("dt_flip")

-- Set up logging
--NOTE in event handlers it won't apply and needs to be set up again!
dlog.log_level(dlog.info)

du.check_min_api_version("7.0.0", "AutoNegadoctor")

local function _(msgid)
    return gettext(msgid)
end

local script_data = {}

script_data.metadata = {
  name = _("AutoNegadoctor"),
  purpose = _("Automatic color negative inversion via the negadoctor module"),
  author = "Ilya Palopezhentsev",
  help = "https://github.com/ipalopezhentsev/darktable_lua"
}

script_data.destroy = nil
script_data.destroy_method = nil
script_data.restart = nil
script_data.show = nil

-- Analysis export size (the LONGEST side, landscape or portrait, so every
-- frame gets about the same pixels). auto_negadoctor.py is resolution-invariant
-- (its size-dependent constants are fractions of the frame), so this can be
-- changed freely without retuning anything.
local EXPORT_MAX_SIDE = 2000

-- darktable export color profile codes (dt_colorspaces_color_profile_type_t)
local DT_COLORSPACE_LIN_REC2020 = 4

-- Tone mappers that distort the export and must be disabled on the scans
local TONE_MAPPER_OPS = { "agx", "filmicrgb", "sigmoid", "basecurve" }

-- ===================================================================
-- Results parsing
-- ===================================================================

-- Parse negadoctor results (OK|stem|params=hex / ERR|stem|msg; DETAIL
-- ignored). A roll-level VIGNETTE line carries the ready lens-module params
-- (gz04 blob) with the fitted manual vignette correction.
-- Returns results list, vignette table (or nil).
local function parse_nega_results(results_file_path)
  local file = io.open(results_file_path, "r")
  if not file then
    dlog.msg(dlog.error, "parse_nega_results", "Failed to open results file: " .. results_file_path)
    return nil
  end

  local results = {}
  local vignette = nil
  for line in file:lines() do
    local status, rest = line:match("^(%u+)|(.+)$")
    if status == "OK" then
      local filename, params_hex = rest:match("^([^|]+)|params=([0-9a-fA-F]+)$")
      if filename and #params_hex == 152 then
        results[#results + 1] = {
          status = "success",
          filename = filename,
          params_hex = params_hex,
        }
      else
        dlog.msg(dlog.warn, "parse_nega_results", "Malformed OK line: " .. line)
      end
    elseif status == "ERR" then
      local filename, error_msg = rest:match("^([^|]+)|(.+)$")
      if filename then
        results[#results + 1] = { status = "error", filename = filename, error = error_msg }
      end
    elseif status == "VIGNETTE" then
      local lens_params = rest:match("|params=([%w%+/=]+)$")
      -- plain-hex copy of the same blob (newer results only): apply patches each
      -- image's own EXIF lens identity into it (lens_params_for_image)
      local params_hex = rest:match("|params_hex=(%x+)|")
      local strength = rest:match("strength=([%d%.%-]+)")
      if lens_params then
        vignette = { params = lens_params, params_hex = params_hex, strength = strength }
        dlog.msg(dlog.info, "parse_nega_results",
          "Vignette correction found, strength=" .. tostring(strength))
      end
    end
    -- DETAIL lines are for humans/logs only
  end

  file:close()
  return results, vignette
end

-- Parse applied_results.txt written by the debug UI on close (annotate+apply
-- flow): one `OK|stem|params=<hex>|crop=L,T,R,B` line per frame, where
-- params are the user's corrections applied over the auto analysis (auto where
-- none) and crop is normalized [left,top,right,bottom] positions in [0,1], or
-- `none`; optionally followed by `|flip=<code>|flip_base=<code>`.
-- Returns a results list (or nil when the file is missing/empty).
local function parse_applied_results(results_file_path)
  local file = io.open(results_file_path, "r")
  if not file then
    dlog.msg(dlog.warn, "parse_applied_results", "No applied results file: " .. results_file_path)
    return nil
  end

  local results = {}
  for line in file:lines() do
    local status, rest = line:match("^(%u+)|(.+)$")
    if status == "OK" then
      -- crop is the last field; tolerate an optional legacy `|flag=...` suffix
      -- written by older sessions (the bad-inversion flag was removed).
      local filename, params_hex, crop_str = rest:match(
        "^([^|]+)|params=([0-9a-fA-F]+)|crop=([^|]+)")
      if filename and #params_hex == 152 then
        local crop = nil
        if crop_str ~= "none" then
          local l, t, r, b = crop_str:match(
            "^([%d%.%-]+),([%d%.%-]+),([%d%.%-]+),([%d%.%-]+)$")
          if l then
            crop = { left = tonumber(l), top = tonumber(t),
                     right = tonumber(r), bottom = tonumber(b) }
          end
        end
        -- Orientation (optional, after crop): `flip=<code>` = the flip code the
        -- frame must carry to show what the UI showed (the crop positions are
        -- in that frame), `flip_base=<code>` = the frame's base orientation
        -- at export time (see apply_orientation). Absent = keep darktable's.
        local flip = tonumber(rest:match("|flip=(%-?%d+)"))
        local flip_base = tonumber(rest:match("|flip_base=(%-?%d+)"))
        results[#results + 1] = {
          status = "success",
          filename = filename,
          params_hex = params_hex,
          crop = crop,
          flip = flip and math.tointeger(flip),
          flip_base = flip_base and math.tointeger(flip_base),
        }
      else
        dlog.msg(dlog.warn, "parse_applied_results", "Malformed OK line: " .. line)
      end
    end
  end

  file:close()
  if #results == 0 then return nil end
  return results
end

-- Parse close_choices.txt written by the debug UI's finish dialog:
-- `apply=0|1` + `delete_temp=0|1`. Returns { apply=bool, delete_temp=bool },
-- or nil when the file is missing (UI closed without the dialog / cancelled).
local function parse_close_choices(export_dir)
  local file = io.open(export_dir .. "/close_choices.txt", "r")
  if not file then return nil end
  local choices = { apply = false, delete_temp = false }
  for line in file:lines() do
    local k, v = line:match("^([%w_]+)=(%d+)$")
    if k == "apply" then choices.apply = (v == "1")
    elseif k == "delete_temp" then choices.delete_temp = (v == "1") end
  end
  file:close()
  return choices
end

-- Path to the Rust debug UI (auto_negadoctor_rs): $NEGA_RUST_UI overrides,
-- else the release binary (falling back to the debug build during development).
local function rust_ui_binary()
  local env = os.getenv("NEGA_RUST_UI")
  if env and env ~= "" then return env end
  local exe = (package.config:sub(1, 1) == "\\") and "nega-debug.exe" or "nega-debug"
  local target = script_dir .. "../auto_negadoctor_rs/target/"
  local release = target .. "release/" .. exe
  if df.check_if_file_exists(release) then return release end
  local debug = target .. "debug/" .. exe
  if df.check_if_file_exists(debug) then return debug end
  return release
end

-- Parse banding_results.txt written by the debug UI on close (scanner rolls,
-- specs/12_scanner_banding.md): per frame its whole banding fix (the main
-- stripe, the faint bands, the offset columns: banding_pattern.py),
--   PATTERN|stem|w=<px>|h=<px>|pfm=<mask file>|ev=<r>,<g>,<b>|raster=<gz>,<gz>,<gz>
--          |exposure=<hex>,<hex>,<hex>|blend=<hex>,<hex>,<hex>
-- = our 3 rasterfile instances (one channel of the mask file each) + 3
-- exposure instances masked by them, for a scanner file of w x h, or
--   NOPATTERN|stem   (none: earlier ones of ours are turned off).
-- Returns { [stem] = { w, h, pfm, ev = {3}, raster = {3}, exposure = {3},
-- blend = {3} } | { none = true } }, or nil when the file is missing (a camera
-- roll: banding untouched) or written by an older debug UI (the retired drawn
-- fix's BAND / FORM / NOBAND lines: untouched too, logged).
local function split3(s, pat)
  if not s then return nil end
  local out = {}
  for v in s:gmatch(pat) do out[#out + 1] = v end
  return #out == 3 and out or nil
end

local function parse_banding_results(path)
  local file = io.open(path, "r")
  if not file then return nil end
  local patterns, retired = {}, false
  for line in file:lines() do
    local kind, stem, rest = line:match("^(%u+)|([^|]+)|?(.*)$")
    if kind == "NOPATTERN" then
      patterns[stem] = { none = true }
    elseif kind == "PATTERN" then
      local w = tonumber(rest:match("^w=(%d+)") or rest:match("|w=(%d+)"))
      local h = tonumber(rest:match("|h=(%d+)"))
      local pfm = rest:match("|pfm=([^|]+)")
      local ev = split3(rest:match("|ev=([^|]+)"), "[^,]+")
      local raster = split3(rest:match("|raster=([^|]+)"), "[^,]+")
      local exposure = split3(rest:match("|exposure=([^|]+)"), "[^,]+")
      local blend = split3(rest:match("|blend=([^|]+)"), "[^,]+")
      local good = w and h and pfm and ev and raster and exposure and blend
      if good then
        for k = 1, 3 do
          ev[k] = tonumber(ev[k])
          good = good and ev[k] ~= nil and #exposure[k] == 56
                 and exposure[k]:match("^%x+$") ~= nil
                 and blend[k]:match("^%x+$") ~= nil and #blend[k] >= 832
                 and raster[k]:match("^gz%d+[%w%+/=]+$") ~= nil
        end
      end
      if good then
        patterns[stem] = { w = math.tointeger(w), h = math.tointeger(h), pfm = pfm,
                           ev = ev, raster = raster, exposure = exposure,
                           blend = blend }
      else
        dlog.msg(dlog.warn, "parse_banding_results", "Malformed PATTERN line for " .. stem)
      end
    elseif kind == "BAND" or kind == "FORM" or kind == "NOBAND" then
      retired = true
    end
  end
  file:close()
  if retired then
    -- its PATTERN lines carry only the faint bands: applying them would turn
    -- the drawn stripe fix off without replacing it
    dlog.msg(dlog.warn, "parse_banding_results",
      "banding_results.txt from an older debug UI (drawn stripe fix) - banding left untouched")
    return nil
  end
  return patterns
end

-- ===================================================================
-- XMP helpers
-- ===================================================================

-- Helper: Find the highest history item num in XMP content
local find_max_history_num = dtu.find_max_history_num

-- Helper: Generate a random hex string of given length
local generate_random_hex = dtu.generate_random_hex

-- Helper: Generate darktable-format timestamp (microseconds since 0001-01-01)
local generate_darktable_timestamp = dtu.generate_darktable_timestamp

-- Iterate all history <rdf:li .../> entries in an XMP. Returns a list of
-- { s = start_pos, e = end_pos, text, num, operation, enabled }.
local function scan_history_entries(xmp_content)
  local entries = {}
  local init = 1
  while true do
    local s, e = xmp_content:find("<rdf:li.-/>", init)
    if not s then break end
    local text = xmp_content:sub(s, e)
    local op = text:match('darktable:operation="([^"]+)"')
    if op then  -- masks_history entries have no operation attribute
      entries[#entries + 1] = {
        s = s, e = e, text = text,
        num = tonumber(text:match('darktable:num="(%d+)"')) or -1,
        operation = op,
        enabled = text:match('darktable:enabled="(%d)"') == "1",
      }
    end
    init = e + 1
  end
  return entries
end

-- Check whether an operation is ACTIVE in the XMP. A module can appear in
-- several history entries (toggling it off appends a NEW enabled="0" entry and
-- leaves the older enabled="1" one behind), so its effective state is decided
-- by the HIGHEST-num entry below history_end, not by "any enabled entry
-- exists" — otherwise a stale earlier-enabled entry makes a currently-OFF
-- module (e.g. agx scrolled back / disabled) look active.
local function has_enabled_module(xmp_content, opname)
  local history_end = tonumber(xmp_content:match('darktable:history_end="(%d+)"')) or 999
  local latest = nil
  for i, entry in ipairs(scan_history_entries(xmp_content)) do
    if entry.operation == opname and entry.num < history_end then
      if not latest or entry.num > latest.num then latest = entry end
    end
  end
  return latest ~= nil and latest.enabled
end

-- Read an image's XMP sidecar content, or nil when the file doesn't exist.
local function read_xmp(image)
  local xmp_path = image.sidecar
  if not xmp_path then return nil, nil end
  local f = io.open(xmp_path, "r")
  if not f then return nil, xmp_path end
  local content = f:read("*all")
  f:close()
  return content, xmp_path
end

-- Operations whose ACTIVE history entries must be neutralized before the
-- analysis export so a re-edit still exports the CLEAN negative (un-inverted,
-- un-cropped, un-vignette-corrected) the analysis needs. Restored right after.
local CLEAN_EXPORT_OPS = { negadoctor = true, crop = true, lens = true }

-- Scanner banding (specs/12_scanner_banding.md): a film scanner's fixed stripe,
-- its faint bands and offset columns, cancelled together by the PATTERN
-- instances below. Until 2026-12-15 the stripe had an exposure instance of its
-- own (this multi_name = banding.py's MULTI_NAME) through a drawn mask whose
-- forms carry the same name as a prefix: RETIRED — an apply turns an earlier
-- one off (retire_drawn_banding), Remove strips it and its forms. Every
-- instance of ours is off in the analysis export (the stripe must stay visible
-- to be measured), and applying never forces a re-export (export_fingerprint).
local BANDING_NAME = "auto_negadoctor banding"
local BANDING_RESULTS = "banding_results.txt"
local EXPOSURE_MODVERSION = 7

local function is_banding_entry(entry_text)
  return entry_text:match('darktable:multi_name="([^"]*)"') == BANDING_NAME
end

-- A masks_history row of one of our forms ("auto_negadoctor banding",
-- "auto_negadoctor banding 3a", …).
local function is_banding_row(row_text)
  local name = row_text:match('darktable:mask_name="([^"]*)"')
  return name ~= nil and (name == BANDING_NAME
                          or name:sub(1, #BANDING_NAME + 1) == BANDING_NAME .. " ")
end

-- A frame's whole banding fix (banding_pattern.py, specs/12 "One correction":
-- the main stripe, the faint bands, the offset columns) is cancelled by 3
-- rasterfile instances of ours (one channel of a mask file next to the
-- scanner file each) + 3 exposure instances masked by them, all named
-- PATTERN_NAME .. " R" / " G" / " B" (banding_pattern.MULTI_NAME).
local PATTERN_NAME = "auto_negadoctor pattern"
local PATTERN_CHANNELS = { "R", "G", "B" }
local RASTERFILE_MODVERSION = 1
local DEFAULT_BLEND = "gz11eJxjYIAACQYYOOHEgAZY0QWAgBGLGANDgz0Ej1Q+dcF/IADRAGpyHQU="

-- 1..3 (R/G/B) for an entry of one of our pattern instances, else nil.
local function pattern_channel(entry_text)
  local name = entry_text:match('darktable:multi_name="([^"]*)"')
  if not name then return nil end
  for k, c in ipairs(PATTERN_CHANNELS) do
    if name == PATTERN_NAME .. " " .. c then return k end
  end
  return nil
end

local function is_pattern_entry(entry_text)
  return pattern_channel(entry_text) ~= nil
end

local function is_banding_or_pattern(entry_text)
  return is_banding_entry(entry_text) or is_pattern_entry(entry_text)
end

-- Our instances as an opset (xmp_with_modules_disabled /
-- remove_modules_in_place): exposure entries of OUR instances only (the
-- pattern's + a retired drawn one), and our rasterfile instances.
local BANDING_OPS = { exposure = is_banding_or_pattern, rasterfile = is_pattern_entry }

-- Return the params hex of the ACTIVE entry for `opname` (the highest-num
-- entry below history_end, provided it is enabled), or nil if the module is
-- not effectively active. Mirrors has_enabled_module's latest-entry-wins
-- semantics so a later disabling entry hides an older enabled one. Used to
-- capture the currently-applied look so a continuous-edit re-run can seed the
-- debug UI from the XMP even when no annotation sidecar survives.
local function active_module_params(xmp_content, opname)
  local history_end = tonumber(xmp_content:match('darktable:history_end="(%d+)"')) or 999
  local latest = nil
  for i, entry in ipairs(scan_history_entries(xmp_content)) do
    if entry.operation == opname and entry.num < history_end then
      if not latest or entry.num > latest.num then latest = entry end
    end
  end
  if not latest or not latest.enabled then return nil end
  return latest.text:match('darktable:params="([^"]*)"')
end

-- Return a copy of xmp_content with every history entry whose operation is in
-- `opset` forced to enabled="0" (a value may instead be a function(entry_text)
-- -> bool picking WHICH entries of that operation, as in remove_modules_in_place).
-- Splices from the end so earlier match positions stay valid while we rewrite.
local function xmp_with_modules_disabled(xmp_content, opset)
  local entries = scan_history_entries(xmp_content)
  table.sort(entries, function(a, b) return a.s > b.s end)
  for i, entry in ipairs(entries) do
    local pick = opset[entry.operation]
    if type(pick) == "function" then pick = pick(entry.text) end
    if pick and entry.enabled then
      local disabled = entry.text:gsub('darktable:enabled="%d"',
        'darktable:enabled="0"')
      xmp_content = xmp_content:sub(1, entry.s - 1) .. disabled ..
                    xmp_content:sub(entry.e + 1)
    end
  end
  return xmp_content
end

-- The XMP the analysis export must render: on an inverted frame (active
-- negadoctor) the apply-flow modules (negadoctor + crop + lens) disabled, on any
-- frame our scanner-banding exposure disabled (the analysis measures the stripe:
-- an export without it would find none and the next apply would take the fix
-- away again), and our own flip entries neutralized (dt_flip.neutralize), so the
-- export is taken at the frame's BASE orientation — a frame turned by us is
-- analysed unturned, like the rest of the roll. Returns the clean content and
-- whether negadoctor/crop/lens were disabled.
local function clean_export_xmp(xmp_content)
  local inverted = has_enabled_module(xmp_content, "negadoctor")
  local clean = xmp_content
  if inverted then
    clean = xmp_with_modules_disabled(clean, CLEAN_EXPORT_OPS)
  end
  clean = xmp_with_modules_disabled(clean, BANDING_OPS)
  clean = nflip.neutralize(clean)
  return clean, inverted
end

-- xmp_content as if our banding fix had never been applied: our rasterfile +
-- exposure entries out (+ the retired drawn instance's; not renumbered: the
-- pipeline signature reads no numbers), the masks snapshots of the drawn
-- fix's steps out, and its forms out of every other snapshot.
-- insert_masks_rows / drop_masks_rows are exact inverses, so a frame's export
-- fingerprint is the same before and after an apply of ours.
local function xmp_without_banding(xmp_content)
  local entries = scan_history_entries(xmp_content)
  table.sort(entries, function(a, b) return a.s > b.s end)
  local ours = {}
  for i, entry in ipairs(entries) do
    local main = entry.operation == "exposure" and is_banding_entry(entry.text)
    if main or ((entry.operation == "exposure" or entry.operation == "rasterfile")
                and is_pattern_entry(entry.text)) then
      if main then ours[entry.num] = true end
      local s = entry.s
      while s > 1 and xmp_content:sub(s - 1, s - 1):match("%s") do s = s - 1 end
      xmp_content = xmp_content:sub(1, s - 1) .. xmp_content:sub(entry.e + 1)
    end
  end
  if next(ours) == nil then return xmp_content end
  return (dtu.drop_masks_rows(xmp_content, function(row)
    local m = tonumber(row:match('darktable:mask_num="(%d+)"') or "")
    return (m ~= nil and ours[m]) or is_banding_row(row)
  end))
end

-- Continuous edit: for each image whose XMP differs from its clean export state
-- (clean_export_xmp: an ACTIVE negadoctor, or a flip entry of ours), temporarily
-- write the clean XMP and reload, so the analysis export is the clean,
-- unturned negative. Returns two lists: restore records { image, xmp_path,
-- original } for restore_xmps(), and applied-state records { stem, negadoctor,
-- crop } capturing the currently applied params of the INVERTED frames so
-- Python can seed the debug UI from the XMP (continuous edit).
-- Only frames actually changed are recorded.
local function disable_modules_for_clean_export(images)
  local restore_records = {}
  local applied_state = {}
  for i, image in ipairs(images) do
    local xmp_content, xmp_path = read_xmp(image)
    if xmp_content and xmp_path then
      local clean, inverted = clean_export_xmp(xmp_content)
      if clean ~= xmp_content then
        local file = io.open(xmp_path, "w")
        if file then
          file:write(clean)
          file:close()
          image:apply_sidecar(xmp_path)
          restore_records[#restore_records + 1] =
            { image = image, xmp_path = xmp_path, original = xmp_content }
          if inverted then
            local base_name = image.filename:match("(.+)%..+$") or image.filename
            applied_state[#applied_state + 1] = {
              stem = df.sanitize_filename(base_name),
              negadoctor = active_module_params(xmp_content, "negadoctor"),
              crop = active_module_params(xmp_content, "crop"),
            }
          end
          dlog.msg(dlog.info, "disable_modules_for_clean_export",
            "Temporarily exporting the clean negative (no negadoctor/crop/lens, " ..
            "base orientation) for " .. image.filename)
        else
          dlog.msg(dlog.warn, "disable_modules_for_clean_export",
            "Could not open XMP to disable modules: " .. xmp_path)
        end
      end
    end
  end
  return restore_records, applied_state
end

-- Undo disable_modules_for_clean_export: rewrite each saved XMP with its
-- original content and reload, restoring the user's active inversion.
local function restore_xmps(restore_records)
  for i, rec in ipairs(restore_records) do
    local file = io.open(rec.xmp_path, "w")
    if file then
      file:write(rec.original)
      file:close()
      rec.image:apply_sidecar(rec.xmp_path)
      dlog.msg(dlog.info, "restore_xmps",
        "Restored original XMP for " .. rec.image.filename)
    else
      dlog.msg(dlog.error, "restore_xmps",
        "FAILED to restore XMP (frame left with modules disabled): " .. rec.xmp_path)
      dt.print(string.format(
        _("WARNING: could not restore %s - its inversion is temporarily disabled"),
        rec.image.filename))
    end
  end
end

-- ===================================================================
-- Export reuse (continuous edit): skip the export when a kept temp folder
-- already holds an IDENTICAL export of exactly this selection
-- ===================================================================

-- Everything about the export that is not in the XMP. Bump the trailing version
-- whenever the export recipe changes (format, size, profile) so old exports are
-- never reused for a different recipe.
local EXPORT_SETTINGS_SIG = string.format("long=%d|tiff32|icc=%d|v2",
  EXPORT_MAX_SIDE, DT_COLORSPACE_LIN_REC2020)

-- source raw path -> export dir of its latest kept analysis export
local EXPORT_INDEX = (os.getenv("TEMP") or os.getenv("TMP") or "/tmp")
  .. "/darktable_autonegadoctor_index.txt"

local function source_path_of(image)
  return image.path .. "/" .. image.filename
end

local function safe_stem_of(image)
  local base_name = image.filename:match("(.+)%..+$") or image.filename
  return df.sanitize_filename(base_name)
end

-- Fingerprint of what the analysis export of `image` renders right now: the
-- XMP pipeline as the clean export renders it (clean_export_xmp: minus
-- negadoctor/crop/lens when they get disabled, our flip entries neutralized to
-- the base orientation — so applying a turn doesn't force a re-export — and
-- without our banding fix: xmp_without_banding) + the export recipe. nil when
-- the XMP can't be read (=> never reuse).
local function export_fingerprint(image)
  local xmp_content = read_xmp(image)
  if not xmp_content then return nil end
  local clean, inverted = clean_export_xmp(xmp_content)
  local excluded = inverted and CLEAN_EXPORT_OPS or {}
  return dtu.fnv1a64_hex(EXPORT_SETTINGS_SIG .. "\n" ..
                         dtu.pipeline_signature(xmp_without_banding(clean), excluded))
end

-- Orientation facts of the selection for Python (orientation_state.txt, one
-- `stem|base=<code>|now=<code>` line per frame with an XMP): `base` = the flip
-- code the analysis export is rendered at (before our first flip entry), `now`
-- = what darktable shows. Codes as darktable stores them (-1 = autodetect,
-- resolved by Python from the raw's EXIF).
local function write_orientation_state(export_dir, images)
  local f = io.open(export_dir .. "/orientation_state.txt", "w")
  if not f then
    dlog.msg(dlog.warn, "write_orientation_state", "Could not write orientation_state.txt")
    return
  end
  for i, image in ipairs(images) do
    local xmp_content = read_xmp(image)
    if xmp_content then
      local st = nflip.state(xmp_content)
      f:write(string.format("%s|base=%d|now=%d\n", safe_stem_of(image), st.base, st.now))
    end
  end
  f:close()
end

-- The selection as export-reuse frame records (dt_utils.find_reusable_export).
local function reuse_frames(images)
  local frames = {}
  for i, image in ipairs(images) do
    frames[i] = { stem = safe_stem_of(image), src = source_path_of(image),
                  fp = export_fingerprint(image) }
  end
  return frames
end

-- Currently-applied params of frames with an ACTIVE negadoctor (same records
-- disable_modules_for_clean_export returns), WITHOUT touching the XMPs — used
-- when an existing export is reused.
local function collect_applied_state(images)
  local applied_state = {}
  for i, image in ipairs(images) do
    local xmp_content = read_xmp(image)
    if xmp_content and has_enabled_module(xmp_content, "negadoctor") then
      applied_state[#applied_state + 1] = {
        stem = safe_stem_of(image),
        negadoctor = active_module_params(xmp_content, "negadoctor"),
        crop = active_module_params(xmp_content, "crop"),
      }
    end
  end
  return applied_state
end

-- Pre-flight check over the selection. Returns ok, plus prints warnings.
-- Aborts (returns false) when any frame has an ACTIVE negadoctor entry (the
-- analysis export would already be inverted) UNLESS annotate_apply is set: the
-- continuous-edit flow re-analyzes such frames by temporarily disabling the
-- apply-flow modules for the export (see disable_modules_for_clean_export) and
-- adds a fresh negadoctor history entry on apply. Warns about tone mappers
-- (agx/filmic/sigmoid/basecurve) and missing XMPs (in-place apply needs one).
local function preflight_check(images, annotate_apply)
  local inverted = {}
  local tone_mapped = {}
  local missing_xmp = 0

  for i, image in ipairs(images) do
    local xmp = read_xmp(image)
    if not xmp then
      missing_xmp = missing_xmp + 1
    else
      if has_enabled_module(xmp, "negadoctor") then
        inverted[#inverted + 1] = image.filename
      end
      for j, op in ipairs(TONE_MAPPER_OPS) do
        if has_enabled_module(xmp, op) then
          tone_mapped[#tone_mapped + 1] = image.filename .. " (" .. op .. ")"
          break
        end
      end
    end
  end

  if #inverted > 0 then
    if annotate_apply then
      -- Continuous edit: don't abort. The export step disables negadoctor/
      -- crop/lens on these frames so the analysis sees the clean negative, and
      -- the apply step adds a NEW negadoctor (+crop) history entry on top.
      dt.print(string.format(
        _("Continuous edit: %d frame(s) already inverted (e.g. %s) - re-analyzing the clean negative; a new history entry is added on apply."),
        #inverted, inverted[1]))
      dlog.msg(dlog.info, "preflight_check",
        "Continuous edit mode: re-analyzing already-inverted frames: " ..
        table.concat(inverted, ", "))
    else
      dt.print(string.format(
        _("ABORT: %d frame(s) already have negadoctor enabled (e.g. %s). Run AutoNegadoctor_Remove first."),
        #inverted, inverted[1]))
      dlog.msg(dlog.error, "preflight_check",
        "Aborting: negadoctor already enabled on " .. table.concat(inverted, ", "))
      return false
    end
  end

  if #tone_mapped > 0 then
    dt.print(string.format(
      _("WARNING: tone mapper enabled on %d frame(s) (e.g. %s) - this distorts the analysis; disable it for negative scans"),
      #tone_mapped, tone_mapped[1]))
    dlog.msg(dlog.warn, "preflight_check",
      "Tone mapper active on: " .. table.concat(tone_mapped, ", "))
  end

  if missing_xmp > 0 then
    dt.print(string.format(
      _("Note: %d frame(s) have no XMP sidecar yet - applying will fail for them (open them once in darkroom first)"),
      missing_xmp))
  end

  return true
end

-- ===================================================================
-- Apply / remove negadoctor in XMP
-- ===================================================================

-- Helper: Create negadoctor module XML entry (modversion 2, single instance)
local function create_negadoctor_module_xml(num, params_hex)
  return string.format([[     <rdf:li
      darktable:num="%d"
      darktable:operation="negadoctor"
      darktable:enabled="1"
      darktable:modversion="2"
      darktable:params="%s"
      darktable:multi_name=""
      darktable:multi_name_hand_edited="0"
      darktable:multi_priority="0"
      darktable:blendop_version="14"
      darktable:blendop_params="gz11eJxjYIAACQYYOOHEgAZY0QWAgBGLGANDgz0Ej1Q+dcF/IADRAGpyHQU="/>]],
    num, params_hex)
end

-- Update change_timestamp + history_current_hash, write the XMP and reload it.
local function finalize_xmp(image, xmp_path, xmp_content, context)
  local timestamp = generate_darktable_timestamp()
  local with_ts, count_ts = xmp_content:gsub(
    'darktable:change_timestamp="%-?%d+"',
    string.format('darktable:change_timestamp="%d"', timestamp))
  if count_ts > 0 then
    xmp_content = with_ts
  end

  local new_hash = generate_random_hex(32)
  local with_hash, count_hash = xmp_content:gsub(
    'darktable:history_current_hash="[%x]+"',
    string.format('darktable:history_current_hash="%s"', new_hash))
  if count_hash > 0 then
    xmp_content = with_hash
  end

  local file = io.open(xmp_path, "w")
  if not file then
    error("Failed to open XMP file for writing: " .. xmp_path)
  end
  file:write(xmp_content)
  file:close()

  dlog.msg(dlog.info, context,
    string.format("Written XMP, timestamp=%d, hash=%s", timestamp, new_hash))

  image:apply_sidecar(xmp_path)
  dlog.msg(dlog.info, context, "XMP reloaded successfully")
end

-- Pack a Lua number as a little-endian 32-bit float and hex-encode it.
local float_to_le_hex = dtu.float_to_le_hex

-- Helper: Create crop module XML entry (modversion 3). params = 4 LE floats
-- (left, top, right, bottom edge positions in [0,1]) + 8 zero bytes (angle +
-- pad). The crop module runs after flip in the pipe, so these positions are in
-- the displayed/oriented frame: the UI maps its crop by the frame's turn into
-- the frame the flip entry (apply_orientation) makes darktable show.
local function create_crop_module_xml(num, params_hex)
  return string.format([[     <rdf:li
      darktable:num="%d"
      darktable:operation="crop"
      darktable:enabled="1"
      darktable:modversion="3"
      darktable:params="%s"
      darktable:multi_name=""
      darktable:multi_name_hand_edited="0"
      darktable:multi_priority="0"
      darktable:blendop_version="14"
      darktable:blendop_params="gz11eJxjYIAACQYYOOHEgAZY0QWAgBGLGANDgz0Ej1Q+dcF/IADRAGpyHQU="/>]],
    num, params_hex)
end

-- Insert a brand-new history entry (never replaces an existing one) just before
-- the history </rdf:Seq>. history_end protection (auto_retouch fix): the new num
-- is max(scanned_max, history_end-1)+1 so disabled trailing steps aren't
-- reactivated. make_entry_xml(num) builds the <rdf:li/>. Returns the updated
-- content and the new num.
local function insert_history_entry(xmp_content, make_entry_xml)
  local scanned_max = find_max_history_num(xmp_content)
  local current_history_end = tonumber(xmp_content:match('darktable:history_end="(%d+)"')) or 0
  local new_history_num = math.max(scanned_max, current_history_end - 1) + 1
  local new_history_end = new_history_num + 1
  local module_xml = make_entry_xml(new_history_num)
  local before_seq_end = xmp_content:find("</rdf:Seq>%s*</darktable:history>")
  if not before_seq_end then
    error("Could not find history sequence end tag in XMP")
  end
  xmp_content = xmp_content:sub(1, before_seq_end - 1) .. "\n" ..
                module_xml .. "\n" ..
                xmp_content:sub(before_seq_end)
  xmp_content = xmp_content:gsub('darktable:history_end="%d+"',
    string.format('darktable:history_end="%d"', new_history_end))
  return xmp_content, new_history_num
end

-- Annotate+apply flow: ALWAYS insert a NEW negadoctor history entry (per the
-- user's request: "create new history item if negadoctor already exists"), so
-- the annotation-tuned inversion is a fresh, active step on top. Any prior
-- negadoctor entry (continuous edit re-runs leave it ENABLED) is left untouched
-- in the history; the new higher-num step wins as the active params, and the
-- earlier edits stay scrollable in the history stack.
local function apply_negadoctor_new_item(image, params_hex)
  dlog.msg(dlog.info, "apply_negadoctor_new_item", "Called for " .. image.filename)

  local success, error_msg = pcall(function()
    local xmp_content, xmp_path = read_xmp(image)
    if not xmp_path then
      error("No sidecar path for image: " .. image.filename)
    end
    if not xmp_content then
      error("XMP sidecar does not exist yet for " .. image.filename ..
            " - open the image once in darkroom so darktable creates it")
    end

    local new_num
    xmp_content, new_num = insert_history_entry(xmp_content, function(num)
      return create_negadoctor_module_xml(num, params_hex)
    end)
    dlog.msg(dlog.info, "apply_negadoctor_new_item",
      string.format("Inserted new negadoctor entry at num=%d", new_num))

    finalize_xmp(image, xmp_path, xmp_content, "apply_negadoctor_new_item")
    dt.print(_("  Negadoctor applied (new history item) - check darkroom view"))
  end)

  if not success then
    dlog.msg(dlog.error, "apply_negadoctor_new_item", string.format("Failed: %s", tostring(error_msg)))
    return false, error_msg or "Unknown error"
  end

  return true, nil
end

-- Annotate+apply flow: insert a NEW crop history entry from normalized
-- [left, top, right, bottom] positions in [0,1] (the user's crop annotation, or
-- the auto content border). Like negadoctor, a fresh active step on top so the
-- just-computed crop wins. The positions are in the displayed frame, so
-- apply_orientation must have run first (and succeeded).
local function apply_crop_new_item(image, crop)
  dlog.msg(dlog.info, "apply_crop_new_item", string.format(
    "Called for %s L=%.4f T=%.4f R=%.4f B=%.4f",
    image.filename, crop.left, crop.top, crop.right, crop.bottom))

  local success, error_msg = pcall(function()
    local xmp_content, xmp_path = read_xmp(image)
    if not xmp_path then
      error("No sidecar path for image: " .. image.filename)
    end
    if not xmp_content then
      error("XMP sidecar does not exist yet for " .. image.filename ..
            " - open the image once in darkroom so darktable creates it")
    end

    local params_hex = float_to_le_hex(crop.left) ..
                       float_to_le_hex(crop.top) ..
                       float_to_le_hex(crop.right) ..
                       float_to_le_hex(crop.bottom) ..
                       "0000000000000000"

    local new_num
    xmp_content, new_num = insert_history_entry(xmp_content, function(num)
      return create_crop_module_xml(num, params_hex)
    end)
    dlog.msg(dlog.info, "apply_crop_new_item",
      string.format("Inserted new crop entry at num=%d", new_num))

    finalize_xmp(image, xmp_path, xmp_content, "apply_crop_new_item")
  end)

  if not success then
    dlog.msg(dlog.error, "apply_crop_new_item", string.format("Failed: %s", tostring(error_msg)))
    return false, error_msg or "Unknown error"
  end

  return true, nil
end

-- Byte offsets of the lens-identity fields in darktable's lens-module params
-- (dt_iop_lens_params_t, modversion 10, 356 bytes): the floats crop factor /
-- focal length / aperture / focus distance and the two char[128] lensfun search
-- strings. Everything else in the blob (method, modify flags, fine-tunes, the
-- fitted manual vignette) comes from Python's template.
local LENS_PARAMS_BYTES = 356
local LENS_OFF_CROP, LENS_OFF_FOCAL, LENS_OFF_APERTURE, LENS_OFF_DISTANCE = 16, 20, 24, 28
local LENS_OFF_CAMERA, LENS_OFF_LENS, LENS_NAME_BYTES = 36, 164, 128

-- Overwrite the bytes at `byte_off` of a hex blob with `patch_hex`.
local function hex_patch(hex, byte_off, patch_hex)
  local s = byte_off * 2
  return hex:sub(1, s) .. patch_hex .. hex:sub(s + #patch_hex + 1)
end

-- A NUL-padded C string of `size` bytes, as hex.
local function cstring_hex(str, size)
  str = str:sub(1, size - 1)
  local h = str:gsub(".", function(c) return string.format("%02x", c:byte()) end)
  return h .. string.rep("00", size - #str)
end

-- darktable's _lens_sanitize (lens.cc): cut an EXIF lens name at the first
-- " or " / " (" — exiv2 lists ambiguous lens IDs as "A or B" — before lensfun
-- searches for it.
local function sanitize_lens_name(name)
  local cut = #name + 1
  for i, pat in ipairs({ " or ", " (" }) do
    local pos = name:find(pat, 1, true)
    if pos and pos > 1 and pos < cut then cut = pos end
  end
  return name:sub(1, cut - 1)
end

-- The roll's lens-module params for ONE image: Python's plain-hex template (with
-- the fitted manual vignette) with the lens IDENTITY taken from this image's own
-- EXIF, the same way darktable's lens module fills its defaults (reload_defaults:
-- camera = EXIF model, lens = sanitized EXIF lens, focal/aperture/crop from EXIF,
-- focus distance 1000 when unknown) — lensfun then resolves both names. Returns
-- nil (caller falls back to the template blob) when there is no hex template
-- (results from an older run) or the image has no camera/lens EXIF.
local function lens_params_for_image(template_hex, image)
  if not template_hex or #template_hex ~= 2 * LENS_PARAMS_BYTES then return nil end
  local model = image.exif_model or ""
  local lens = sanitize_lens_name(image.exif_lens or "")
  if model == "" or lens == "" then return nil end
  local hex = template_hex
  hex = hex_patch(hex, LENS_OFF_CAMERA, cstring_hex(model, LENS_NAME_BYTES))
  hex = hex_patch(hex, LENS_OFF_LENS, cstring_hex(lens, LENS_NAME_BYTES))
  local focal, aperture = image.exif_focal_length or 0, image.exif_aperture or 0
  local distance, crop = image.exif_focus_distance or 0, image.exif_crop or 0
  if focal > 0 then hex = hex_patch(hex, LENS_OFF_FOCAL, float_to_le_hex(focal)) end
  if aperture > 0 then hex = hex_patch(hex, LENS_OFF_APERTURE, float_to_le_hex(aperture)) end
  hex = hex_patch(hex, LENS_OFF_DISTANCE, float_to_le_hex(distance > 0 and distance or 1000.0))
  if crop > 0 then hex = hex_patch(hex, LENS_OFF_CROP, float_to_le_hex(crop)) end
  return hex
end

-- Helper: Create lens module XML entry (modversion 10). `params` is either the
-- per-image plain-hex blob (lens_params_for_image) or Python's gz template blob;
-- darktable reads both encodings.
local function create_lens_module_xml(num, params)
  return string.format([[     <rdf:li
      darktable:num="%d"
      darktable:operation="lens"
      darktable:enabled="1"
      darktable:modversion="10"
      darktable:params="%s"
      darktable:multi_name=""
      darktable:multi_name_hand_edited="0"
      darktable:multi_priority="0"
      darktable:blendop_version="14"
      darktable:blendop_params="gz11eJxjYIAACQYYOOHEgAZY0QWAgBGLGANDgz0Ej1Q+dcF/IADRAGpyHQU="/>]],
    num, params)
end

-- Apply the roll's lens-module entry (vignette correction) to an image's XMP.
-- `vignette` is parse_nega_results' table: the per-image params are built from
-- its plain-hex template + this image's EXIF lens identity
-- (lens_params_for_image), falling back to the gz template blob for results
-- written by an older run.
--   * Frame already INVERTED (active negadoctor): the analysis export had the
--     lens module DISABLED (clean continuous-edit export), so the fitted
--     vignette is ours to write: a NEW lens history entry on top, like the
--     crop/negadoctor ones. This also replaces a stale entry from an earlier
--     run (e.g. one carrying another lens's identity).
--   * Not inverted yet, ENABLED lens entry: left untouched (user-managed - the
--     export was already corrected by it, so the estimate is ~0; no double
--     correction).
--   * Otherwise a disabled entry gets its params replaced and re-enabled, or a
--     new entry is inserted.
-- Returns "applied", "kept" or false, error_msg.
local function apply_lens_in_place(image, vignette)
  local outcome = nil
  local success, error_msg = pcall(function()
    local xmp_content, xmp_path = read_xmp(image)
    if not xmp_path then
      error("No sidecar path for image: " .. image.filename)
    end
    if not xmp_content then
      error("XMP sidecar does not exist yet for " .. image.filename ..
            " - open the image once in darkroom so darktable creates it")
    end

    local params = lens_params_for_image(vignette.params_hex, image)
    if params then
      dlog.msg(dlog.info, "apply_lens_in_place", string.format(
        "%s: lens from EXIF: camera='%s' lens='%s' focal=%s f/%s",
        image.filename, tostring(image.exif_model), tostring(image.exif_lens),
        tostring(image.exif_focal_length), tostring(image.exif_aperture)))
    else
      params = vignette.params
      dlog.msg(dlog.warn, "apply_lens_in_place", image.filename ..
        ": no EXIF lens identity or no hex template (old results) - using the" ..
        " template's camera/lens")
    end

    if has_enabled_module(xmp_content, "negadoctor") then
      local new_num
      xmp_content, new_num = insert_history_entry(xmp_content, function(num)
        return create_lens_module_xml(num, params)
      end)
      dlog.msg(dlog.info, "apply_lens_in_place", string.format(
        "Inverted frame: inserted new lens entry at num=%d", new_num))
      finalize_xmp(image, xmp_path, xmp_content, "apply_lens_in_place")
      outcome = "applied"
      return
    end

    local existing = nil
    for i, entry in ipairs(scan_history_entries(xmp_content)) do
      if entry.operation == "lens" then
        existing = entry
      end
    end

    local current_history_end = tonumber(xmp_content:match('darktable:history_end="(%d+)"')) or 0

    if existing and existing.enabled and existing.num < current_history_end then
      dlog.msg(dlog.info, "apply_lens_in_place",
        "Enabled lens entry already present - keeping the user's correction")
      outcome = "kept"
      return
    end

    if existing then
      local new_entry = existing.text
        :gsub('darktable:params="[^"]*"',
              'darktable:params="' .. params .. '"')
        :gsub('darktable:enabled="%d"', 'darktable:enabled="1"')
      xmp_content = xmp_content:sub(1, existing.s - 1) .. new_entry ..
                    xmp_content:sub(existing.e + 1)
      if existing.num >= current_history_end then
        xmp_content = xmp_content:gsub('darktable:history_end="%d+"',
          string.format('darktable:history_end="%d"', existing.num + 1))
      end
      dlog.msg(dlog.info, "apply_lens_in_place",
        string.format("Replaced existing lens entry num=%d", existing.num))
    else
      local new_num
      xmp_content, new_num = insert_history_entry(xmp_content, function(num)
        return create_lens_module_xml(num, params)
      end)
      dlog.msg(dlog.info, "apply_lens_in_place",
        string.format("Inserted lens entry at num=%d", new_num))
    end

    finalize_xmp(image, xmp_path, xmp_content, "apply_lens_in_place")
    outcome = "applied"
  end)

  if not success then
    dlog.msg(dlog.error, "apply_lens_in_place", string.format("Failed: %s", tostring(error_msg)))
    return false, error_msg or "Unknown error"
  end

  return outcome, nil
end

-- Make the frame show the orientation the UI showed, before its crop is
-- applied (the crop positions are in that frame). `flip` = the flip code it
-- must carry, `flip_base` = its base orientation at export time (the flip
-- before our first entry; our own entries never change it). Returns
--   "none"    no orientation fields (an older session): darktable's kept,
--   "kept"    darktable already shows it,
--   "turned"  a marked flip entry (dt_flip.entry_xml) was added,
--   "changed" the base orientation changed in darktable since the export:
--             nothing written, and the crop must be skipped too,
-- or false, error.
local function apply_orientation(image, result_data)
  if result_data.flip == nil or result_data.flip_base == nil then return "none" end
  local ok, outcome = pcall(function()
    local xmp_content, xmp_path = read_xmp(image)
    if not xmp_path or not xmp_content then
      error("No XMP sidecar for " .. image.filename)
    end
    local st = nflip.state(xmp_content)
    if st.base ~= result_data.flip_base then
      dlog.msg(dlog.warn, "apply_orientation", string.format(
        "%s: base orientation %d at export, %d now - not turning, not cropping",
        image.filename, result_data.flip_base, st.base))
      return "changed"
    end
    if st.now == result_data.flip then return "kept" end
    local new_num
    xmp_content, new_num = insert_history_entry(xmp_content, function(num)
      return nflip.entry_xml(num, result_data.flip)
    end)
    dlog.msg(dlog.info, "apply_orientation", string.format(
      "%s: flip %d -> %d (new entry num=%d)", image.filename, st.now,
      result_data.flip, new_num))
    finalize_xmp(image, xmp_path, xmp_content, "apply_orientation")
    return "turned"
  end)
  if not ok then
    dlog.msg(dlog.error, "apply_orientation", string.format("Failed: %s", tostring(outcome)))
    return false, tostring(outcome)
  end
  return outcome
end

-- An entry of the RETIRED drawn stripe fix (exposure modversion 7 = darktable
-- 5.6; the blend params carry its drawn mask's group id): only ever written to
-- turn an earlier one off.
local function create_banding_module_xml(num, multi_priority, params_hex, blend, enabled)
  return string.format([[     <rdf:li
      darktable:num="%d"
      darktable:operation="exposure"
      darktable:enabled="%d"
      darktable:modversion="%d"
      darktable:params="%s"
      darktable:multi_name="%s"
      darktable:multi_name_hand_edited="1"
      darktable:multi_priority="%d"
      darktable:blendop_version="14"
      darktable:blendop_params="%s"/>]],
    num, enabled and 1 or 0, EXPOSURE_MODVERSION, params_hex, BANDING_NAME,
    multi_priority, blend)
end

-- The retired drawn instance in an XMP: { prio, active (its effective entry
-- below history_end is enabled), params, blend } of its latest entry, or nil.
local function banding_instance(xmp_content)
  local history_end = tonumber(xmp_content:match('darktable:history_end="(%d+)"')) or 999
  local latest, last = nil, nil
  for i, e in ipairs(scan_history_entries(xmp_content)) do
    if e.operation == "exposure" and is_banding_entry(e.text) then
      if not last or e.num > last.num then last = e end
      if e.num < history_end and (not latest or e.num > latest.num) then latest = e end
    end
  end
  local ref = latest or last
  if not ref then return nil end
  return {
    prio = tonumber(ref.text:match('darktable:multi_priority="(%d+)"')) or 0,
    active = latest ~= nil and latest.enabled,
    params = ref.text:match('darktable:params="([^"]*)"'),
    blend = ref.text:match('darktable:blendop_params="([^"]*)"'),
  }
end

-- Turn off a frame's RETIRED drawn stripe fix (until 2026-12-15 the main stripe
-- had an exposure instance of its own; the PATTERN instances now carry it): a
-- new disabled entry of it when it is active. Its forms stay (Remove strips
-- them). Returns "off" / "none", or false, error.
local function retire_drawn_banding(image)
  local ok, outcome = pcall(function()
    local xmp_content, xmp_path = read_xmp(image)
    if not xmp_path or not xmp_content then
      error("No XMP sidecar for " .. image.filename)
    end
    local inst = banding_instance(xmp_content)
    if not (inst and inst.active) then return "none" end
    local new_num
    xmp_content, new_num = insert_history_entry(xmp_content, function(num)
      return create_banding_module_xml(num, inst.prio, inst.params, inst.blend, false)
    end)
    dlog.msg(dlog.info, "retire_drawn_banding", string.format(
      "%s: the old drawn stripe fix turned off (num=%d)", image.filename, new_num))
    finalize_xmp(image, xmp_path, xmp_content, "retire_drawn_banding")
    return "off"
  end)
  if not ok then
    dlog.msg(dlog.error, "retire_drawn_banding", string.format("Failed: %s", tostring(outcome)))
    return false, tostring(outcome)
  end
  return outcome
end

-- One history entry of a banding instance of ours: rasterfile (op
-- "rasterfile", the mask file's params, the default blend) or exposure (its EV,
-- a blend masked by the raster mask of our rasterfile instance of channel k).
local function create_pattern_module_xml(num, op, k, multi_priority, params, blend, enabled)
  return string.format([[     <rdf:li
      darktable:num="%d"
      darktable:operation="%s"
      darktable:enabled="%d"
      darktable:modversion="%d"
      darktable:params="%s"
      darktable:multi_name="%s"
      darktable:multi_name_hand_edited="1"
      darktable:multi_priority="%d"
      darktable:blendop_version="14"
      darktable:blendop_params="%s"/>]],
    num, op, enabled and 1 or 0,
    op == "rasterfile" and RASTERFILE_MODVERSION or EXPOSURE_MODVERSION, params,
    PATTERN_NAME .. " " .. PATTERN_CHANNELS[k], multi_priority, blend)
end

-- Our banding instances in an XMP: { rasterfile = { [k] = inst }, exposure =
-- { [k] = inst } }, inst = { prio, active, params, blend } of the channel's
-- latest entry (as banding_instance).
local function pattern_instances(xmp_content)
  local history_end = tonumber(xmp_content:match('darktable:history_end="(%d+)"')) or 999
  local found = { rasterfile = {}, exposure = {} }
  local latest = { rasterfile = {}, exposure = {} }
  for i, e in ipairs(scan_history_entries(xmp_content)) do
    local set = found[e.operation]
    local k = set and pattern_channel(e.text)
    if k then
      if not set[k] or e.num > set[k].num then set[k] = e end
      local lt = latest[e.operation]
      if e.num < history_end and (not lt[k] or e.num > lt[k].num) then lt[k] = e end
    end
  end
  local out = { rasterfile = {}, exposure = {} }
  for op, set in pairs(found) do
    for k, last in pairs(set) do
      local ref = latest[op][k] or last
      out[op][k] = {
        prio = tonumber(ref.text:match('darktable:multi_priority="(%d+)"')) or 0,
        active = latest[op][k] ~= nil and latest[op][k].enabled,
        params = ref.text:match('darktable:params="([^"]*)"'),
        blend = ref.text:match('darktable:blendop_params="([^"]*)"'),
      }
    end
  end
  return out
end

-- An int32 as 8 little-endian hex characters.
local function le_int32_hex(v)
  return string.format("%02x%02x%02x%02x", v & 0xff, (v >> 8) & 0xff,
                       (v >> 16) & 0xff, (v >> 24) & 0xff)
end

-- The pattern exposure's blend params (plain hex) with the raster mask's
-- source instance = our rasterfile instance's multi_priority (blendop v14
-- raster_mask_instance, byte 408 = hex characters 817..824).
local function pattern_blend(blend_hex, raster_prio)
  return blend_hex:sub(1, 816) .. le_int32_hex(raster_prio) .. blend_hex:sub(825)
end

-- Apply a frame's scanner-banding fix (parse_banding_results' entry: the main
-- stripe, the faint bands, the offset columns in one mask file): per
-- channel a NEW history entry of our rasterfile instance (the mask file next
-- to the scanner file) and of our exposure instance masked by it — their
-- multi_priorities kept across runs, registered in iop_order_list: our
-- rasterfiles after rasterfile,0, our exposures right after them (before flip:
-- the mask is in the scanner file's own orientation). Our RED rasterfile
-- instance is the module's BASE instance (0), green + blue the next free
-- priorities: darktable 5.6 (checked with darktable-cli) wires a consumer to
-- the wrong raster mask when all three are new instances (1, 2, 3 — any
-- order, with or without a user's own instance: the green exposure then reads
-- the red mask); with ours at 0 + two new ones every channel is exact, also
-- next to a user's instance at 1. A frame whose base rasterfile instance is
-- the user's own is therefore skipped ("busy"). Nothing is written when our 6
-- instances already carry exactly these settings. NOPATTERN turns active ones
-- off (new disabled entries). An image whose size isn't the scanner file's is
-- skipped. Returns "applied" / "same" / "off" / "none" / "size" / "nofile" /
-- "busy", or false, error.
local function apply_pattern(image, pat)
  local ok, outcome, detail = pcall(function()
    local xmp_content, xmp_path = read_xmp(image)
    if not xmp_path or not xmp_content then
      error("No XMP sidecar for " .. image.filename)
    end
    local original = xmp_content
    local inst = pattern_instances(xmp_content)
    if pat.none then
      local any = false
      for op, set in pairs(inst) do
        for k, v in pairs(set) do any = any or v.active end
      end
      if not any then return "none" end
      for k = 1, 3 do
        for i, op in ipairs({ "rasterfile", "exposure" }) do
          local v = inst[op][k]
          if v and v.active then
            xmp_content = insert_history_entry(xmp_content, function(num)
              return create_pattern_module_xml(num, op, k, v.prio, v.params, v.blend, false)
            end)
          end
        end
      end
      dlog.msg(dlog.info, "apply_pattern", string.format(
        "%s: no banding fix this time - our instances turned off", image.filename))
      finalize_xmp(image, xmp_path, xmp_content, "apply_pattern")
      return "off"
    end
    local w, h = tonumber(image.width) or 0, tonumber(image.height) or 0
    if w > 0 and h > 0 and (w ~= pat.w or h ~= pat.h) then
      return "size", string.format("%dx%d in darktable, the mask is for %dx%d", w, h,
                                   pat.w, pat.h)
    end
    if not df.check_if_file_exists(pat.pfm) then
      return "nofile", "mask file missing: " .. pat.pfm
    end
    -- priorities: ours kept; a new red rasterfile = the base instance (0, see
    -- above), the other new ones after every existing instance
    if not inst.rasterfile[1] then
      for i, e in ipairs(scan_history_entries(xmp_content)) do
        if e.operation == "rasterfile" and not is_pattern_entry(e.text)
           and (tonumber(e.text:match('darktable:multi_priority="(%d+)"')) or 0) == 0 then
          return "busy", "the frame uses darktable's raster file module (its first " ..
                         "instance) itself"
        end
      end
    end
    local prio = { rasterfile = {}, exposure = {} }
    for i, op in ipairs({ "rasterfile", "exposure" }) do
      local next_free = math.max(dtu.find_max_multi_priority(xmp_content, op), 0) + 1
      for k = 1, 3 do
        if inst[op][k] then
          prio[op][k] = inst[op][k].prio
        elseif op == "rasterfile" and k == 1 then
          prio[op][k] = 0
        else
          prio[op][k] = next_free
          next_free = next_free + 1
        end
      end
    end
    local want = { rasterfile = {}, exposure = {} }
    local same = true
    for k = 1, 3 do
      want.rasterfile[k] = { params = pat.raster[k], blend = DEFAULT_BLEND }
      want.exposure[k] = { params = pat.exposure[k],
                           blend = pattern_blend(pat.blend[k], prio.rasterfile[k]) }
      for i, op in ipairs({ "rasterfile", "exposure" }) do
        local v = inst[op][k]
        same = same and v ~= nil and v.active and v.params == want[op][k].params
               and v.blend == want[op][k].blend
      end
    end
    -- the iop_order pairs (also when the entries are the same: a list that lost
    -- them is repaired)
    local anchor_op, anchor_prio = nil, nil
    for k = 1, 3 do
      local changed, note
      xmp_content, changed, note = dtu.add_instance_to_iop_order(
        xmp_content, "rasterfile", prio.rasterfile[k], anchor_op, anchor_prio)
      if not changed and note ~= nil then
        error("Could not register our rasterfile instance: " .. tostring(note))
      end
      anchor_op, anchor_prio = "rasterfile", prio.rasterfile[k]
    end
    for k = 1, 3 do
      local changed, note
      xmp_content, changed, note = dtu.add_instance_to_iop_order(
        xmp_content, "exposure", prio.exposure[k], anchor_op, anchor_prio)
      if not changed and note ~= nil then
        error("Could not register our exposure instance: " .. tostring(note))
      end
      anchor_op, anchor_prio = "exposure", prio.exposure[k]
    end
    if same then
      if xmp_content ~= original then
        finalize_xmp(image, xmp_path, xmp_content, "apply_pattern")
      end
      return "same"
    end
    for k = 1, 3 do
      for i, op in ipairs({ "rasterfile", "exposure" }) do
        xmp_content = insert_history_entry(xmp_content, function(num)
          return create_pattern_module_xml(num, op, k, prio[op][k], want[op][k].params,
                                           want[op][k].blend, true)
        end)
      end
    end
    dlog.msg(dlog.info, "apply_pattern", string.format(
      "%s: banding fix %.4f / %.4f / %.4f EV (R/G/B), mask %s, rasterfile " ..
      "instances %d,%d,%d, exposure instances %d,%d,%d", image.filename,
      pat.ev[1], pat.ev[2], pat.ev[3], pat.pfm,
      prio.rasterfile[1], prio.rasterfile[2], prio.rasterfile[3],
      prio.exposure[1], prio.exposure[2], prio.exposure[3]))
    finalize_xmp(image, xmp_path, xmp_content, "apply_pattern")
    return "applied"
  end)
  if not ok then
    dlog.msg(dlog.error, "apply_pattern", string.format("Failed: %s", tostring(outcome)))
    return false, tostring(outcome)
  end
  return outcome, detail
end

-- Apply one frame's results (applied_results.txt line) to its image: vignette
-- (lens) first - it precedes negadoctor in the pipe and the negadoctor params
-- assume vignette-corrected input -, then the orientation, the scanner-banding
-- fix (`banding` = parse_banding_results' table, nil = none; before flip, so
-- the orientation doesn't matter to it), the crop (in the oriented frame) and
-- negadoctor, each as a NEW history item. Counts into `stats`.
local function apply_frame_results(image, result_data, vignette, stats, banding)
  if vignette and vignette.params then
    local lens_outcome, lens_err = apply_lens_in_place(image, vignette)
    if lens_outcome == "applied" then
      stats.lens_applied = stats.lens_applied + 1
    elseif lens_outcome == "kept" then
      stats.lens_kept = stats.lens_kept + 1
    else
      dt.print(string.format(_("  Warning: lens/vignette apply failed: %s"),
        lens_err or "Unknown error"))
    end
  end

  local orient, orient_err = apply_orientation(image, result_data)
  if orient == "turned" then
    stats.turned = stats.turned + 1
  elseif orient == "changed" then
    stats.orient_skipped = stats.orient_skipped + 1
    dt.print(string.format(
      _("  Warning: %s was re-oriented in darktable since the export - its turn and crop were NOT applied (re-run to redo them)"),
      image.filename))
  elseif orient == false then
    stats.orient_skipped = stats.orient_skipped + 1
    dt.print(string.format(_("  Warning: orientation apply failed (crop skipped): %s"),
      orient_err or "Unknown error"))
  end

  -- the scanner-banding fix (stripe + faint bands + offset columns): our
  -- instances before flip (the mask file is in the scanner file's orientation);
  -- a retired drawn stripe fix of ours goes off once this one replaced it (or
  -- NOPATTERN said the frame needs none) - a frame skipped below keeps it
  local pat = banding and banding[result_data.filename]
  if pat then
    local p_outcome, p_detail = apply_pattern(image, pat)
    local r_outcome = nil
    if p_outcome == "applied" or p_outcome == "same" or p_outcome == "off"
       or p_outcome == "none" then
      local r_detail
      r_outcome, r_detail = retire_drawn_banding(image)
      if r_outcome == false then
        dt.print(string.format(_("  Warning: %s - the old scanner banding fix could not be turned off: %s"),
          image.filename, r_detail or "Unknown error"))
      end
    end
    if p_outcome == "applied" or p_outcome == "same" then
      stats.band_fixed = (stats.band_fixed or 0) + 1
      if r_outcome == "off" then
        stats.band_retired = (stats.band_retired or 0) + 1
      end
    elseif p_outcome == "off" or (p_outcome == "none" and r_outcome == "off") then
      stats.band_off = (stats.band_off or 0) + 1
    elseif p_outcome == "size" or p_outcome == "nofile" or p_outcome == "busy" then
      stats.band_skipped = (stats.band_skipped or 0) + 1
      dt.print(string.format(
        _("  Warning: %s - scanner banding NOT fixed (%s)"), image.filename, p_detail))
    elseif p_outcome == false then
      stats.band_skipped = (stats.band_skipped or 0) + 1
      dt.print(string.format(_("  Warning: scanner banding fix failed: %s"),
        p_detail or "Unknown error"))
    end
  end

  -- crop (user annotation, else auto content border) as a new history item -
  -- only in the frame it was mapped into
  if result_data.crop and (orient == "none" or orient == "kept" or orient == "turned") then
    local crop_ok, crop_err = apply_crop_new_item(image, result_data.crop)
    if crop_ok then
      stats.cropped = stats.cropped + 1
    else
      stats.crop_failed = stats.crop_failed + 1
      dt.print(string.format(_("  Warning: crop apply failed: %s"),
        crop_err or "Unknown error"))
    end
  end

  -- negadoctor as a NEW history item
  local success, error_msg = apply_negadoctor_new_item(image, result_data.params_hex)
  if success then
    stats.applied = stats.applied + 1
  else
    stats.failed = stats.failed + 1
    dt.print(string.format(_("  *** FAILED to apply: %s ***"), error_msg or "Unknown error"))
  end
end

-- The scanner-banding part of an apply summary ("" when the roll had none).
local function banding_summary(banding, stats)
  if not banding then return "" end
  local out = string.format(_("; scanner banding: %d fixed, %d turned off, %d NOT fixed"),
    stats.band_fixed or 0, stats.band_off or 0, stats.band_skipped or 0)
  if (stats.band_retired or 0) > 0 then
    out = out .. string.format(_(" (%d old stripe fix(es) replaced)"), stats.band_retired)
  end
  return out
end

-- Remove all history entries whose operation is in `opset` (a set like
-- { negadoctor = true, crop = true, lens = true }; a value may instead be a
-- function(entry_text) -> bool that picks WHICH entries of that operation go,
-- e.g. flip = dt_flip.is_marked) from an image's history, for clean re-runs
-- of the apply flow (which writes negadoctor + crop + lens + our flip entries).
-- Renumbers the surviving entries and fixes history_end accordingly.
-- `cleanup` (optional) = function(xmp_content, removed_entries) -> xmp_content,
-- run after the renumbering (e.g. drop_banding_leftovers).
-- Returns outcome ("removed", "none" or false), a per-operation count table,
-- and error_msg.
local function remove_modules_in_place(image, opset, cleanup)
  dlog.msg(dlog.info, "remove_modules_in_place", "Called for " .. image.filename)

  local outcome = nil
  local counts = {}
  local success, error_msg = pcall(function()
    local xmp_content, xmp_path = read_xmp(image)
    if not xmp_path or not xmp_content then
      outcome = "none"   -- no XMP -> nothing to remove
      return
    end

    -- History entries live between <darktable:history> and </darktable:history>;
    -- scan_history_entries only returns entries with an operation attribute,
    -- so masks_history items are never touched.
    local entries = scan_history_entries(xmp_content)
    local removed, survivors = {}, {}
    for i, entry in ipairs(entries) do
      local pick = opset[entry.operation]
      if type(pick) == "function" then pick = pick(entry.text) end
      if pick then
        removed[#removed + 1] = entry
        counts[entry.operation] = (counts[entry.operation] or 0) + 1
      else
        survivors[#survivors + 1] = entry
      end
    end

    if #removed == 0 then
      outcome = "none"
      return
    end

    local old_end = tonumber(xmp_content:match('darktable:history_end="(%d+)"')) or 0
    local removed_below_end = 0
    for i, entry in ipairs(removed) do
      if entry.num < old_end then
        removed_below_end = removed_below_end + 1
      end
    end

    -- Renumber survivors sequentially in their original num order
    table.sort(survivors, function(a, b) return a.num < b.num end)
    local rebuilt = {}
    local new_num_of, removed_nums = {}, {}
    for new_num, entry in ipairs(survivors) do
      rebuilt[#rebuilt + 1] = entry.text:gsub('darktable:num="%d+"',
        string.format('darktable:num="%d"', new_num - 1), 1)
      new_num_of[entry.num] = new_num - 1
    end
    for i, entry in ipairs(removed) do
      removed_nums[entry.num] = true
    end

    -- Replace the whole history <rdf:Seq> content with the rebuilt entries
    local hist_start = xmp_content:find("<darktable:history>")
    local hist_end_tag = xmp_content:find("</darktable:history>")
    if not hist_start or not hist_end_tag then
      error("Could not find <darktable:history> section in XMP")
    end
    local seq_open_s, seq_open_e = xmp_content:find("<rdf:Seq>", hist_start, true)
    local seq_close_s = xmp_content:find("</rdf:Seq>", seq_open_e or hist_start, true)
    if not seq_open_e or not seq_close_s or seq_close_s > hist_end_tag then
      error("Could not find history rdf:Seq in XMP")
    end

    local body = #rebuilt > 0 and ("\n" .. table.concat(rebuilt, "\n") .. "\n    ") or "\n    "
    xmp_content = xmp_content:sub(1, seq_open_e) .. body ..
                  xmp_content:sub(seq_close_s)

    local new_end = math.max(old_end - removed_below_end, 0)
    xmp_content = xmp_content:gsub('darktable:history_end="%d+"',
      string.format('darktable:history_end="%d"', new_end))

    -- The drawn forms (retouch brushes, masks) are filed under the number of
    -- the step they belong to: they must follow the renumbering, else darktable
    -- drops them and e.g. an applied retouch stops healing.
    local masks_moved, masks_dropped
    xmp_content, masks_moved, masks_dropped =
      dtu.renumber_masks_history(xmp_content, new_num_of, removed_nums)
    if cleanup then
      xmp_content = cleanup(xmp_content, removed)
    end

    dlog.msg(dlog.info, "remove_modules_in_place",
      string.format("Removed %d entr%s, history_end %d -> %d (mask rows: %d renumbered, %d dropped)",
        #removed, #removed == 1 and "y" or "ies", old_end, new_end,
        masks_moved, masks_dropped))

    finalize_xmp(image, xmp_path, xmp_content, "remove_modules_in_place")
    outcome = "removed"
  end)

  if not success then
    dlog.msg(dlog.error, "remove_modules_in_place", string.format("Failed: %s", tostring(error_msg)))
    return false, counts, error_msg or "Unknown error"
  end

  return outcome, counts, nil
end

-- ===================================================================
-- Export and detection pipeline
-- ===================================================================

-- Export selected images as 16-bit linear-Rec2020 TIFFs and run the Python
-- analysis. The export ICC preferences are temporarily overridden (the
-- film-base color is out of sRGB gamut) and restored afterwards.
-- Returns: nega_results, filename_to_image, export_dir (or nil on failure /
--   detached debug launch)
local function export_and_detect(images, debug_ui_mode, annotate_apply, rust_ui)
  if not preflight_check(images, annotate_apply) then
    return nil, nil, nil
  end

  -- Fingerprint every frame's CURRENT pipeline (before anything is disabled):
  -- decides whether a kept export can be reused, and is stored with a fresh one.
  local frames = reuse_frames(images)

  local exported_files = {}
  local filename_to_image = {}
  local source_paths = {}
  local restore_records, applied_state = {}, {}
  local fresh_export = false

  -- Continuous edit: re-running on the same selection right after a kept session
  -- (nothing upstream of negadoctor changed) reuses that export as-is.
  local reuse_dir, why_not = nil, nil
  if annotate_apply then
    reuse_dir, why_not = dtu.find_reusable_export(EXPORT_INDEX, frames, ".tif")
    if not reuse_dir then
      dlog.msg(dlog.info, "export_and_detect", "Fresh export: " .. tostring(why_not))
    end
  end
  local export_dir

  if reuse_dir then
    export_dir = reuse_dir
    for i, image in ipairs(images) do
      local stem = safe_stem_of(image)
      table.insert(exported_files, export_dir .. "/" .. stem .. ".tif")
      filename_to_image[stem] = image
      source_paths[stem] = source_path_of(image)
    end
    applied_state = collect_applied_state(images)
    -- The previous session's close decision / results must never be re-read as
    -- this run's (e.g. if the UI crashes before writing new ones).
    os.remove(export_dir .. "/close_choices.txt")
    os.remove(export_dir .. "/applied_results.txt")
    os.remove(export_dir .. "/" .. BANDING_RESULTS)
    -- applied_state.txt is only rewritten below when some frame is still
    -- inverted; after a Remove a stale copy would re-seed the removed look.
    os.remove(export_dir .. "/applied_state.txt")
    dt.print(string.format(
      _("Reusing the existing export of these %d frames (pipeline unchanged): %s"),
      #images, export_dir))
    dlog.msg(dlog.info, "export_and_detect", "Reusing export dir " .. export_dir)
  else
    local temp_dir = os.getenv("TEMP") or os.getenv("TMP") or "/tmp"
    export_dir = temp_dir .. "/darktable_autonegadoctor_" .. os.time()

    if not df.mkdir(export_dir) then
      dt.print(_("Failed to create temp directory: " .. export_dir))
      return nil, nil, nil
    end

    dt.print(string.format(_("Exporting %d images to %s (16-bit linear Rec2020 TIFF)"),
      #images, export_dir))

    -- Temporarily force the export profile to linear Rec2020
    local saved_icctype = dt.preferences.read("darktable", "plugins/lighttable/export/icctype", "integer")
    local saved_iccprofile = dt.preferences.read("darktable", "plugins/lighttable/export/iccprofile", "string")
    dt.preferences.write("darktable", "plugins/lighttable/export/icctype", "integer", DT_COLORSPACE_LIN_REC2020)
    dt.preferences.write("darktable", "plugins/lighttable/export/iccprofile", "string", "")

    -- 32-bit float TIFF: a 16-bit integer TIFF clamps the pipeline at 1.0 and
    -- the film base's red channel exceeds 1.0 with current import defaults,
    -- which would clip the Dmin measurement (found on the first live run)
    local format = dt.new_format("tiff")
    format.bpp = 32
    if format.bpp ~= 32 then
      dt.print(string.format(
        _("WARNING: TIFF bpp=32 rejected (got %s) - film base will be clipped at 1.0"),
        tostring(format.bpp)))
    end
    dlog.msg(dlog.info, "export_and_detect", "TIFF export bpp=" .. tostring(format.bpp))

    -- Continuous edit: on the annotate-apply flow, temporarily disable any active
    -- negadoctor/crop/lens so already-inverted frames export as the clean negative
    -- the analysis needs (and capture their applied params for the UI to seed
    -- from), and put frames we turned back to their base orientation. Restored
    -- right after the export (before the early returns below).
    if annotate_apply then
      restore_records, applied_state = disable_modules_for_clean_export(images)
    end

    local export_ok, export_err = pcall(function()
      for i, image in ipairs(images) do
        -- cap the LONGEST side at EXPORT_MAX_SIDE (landscape and portrait get
        -- the same pixel count). darktable takes scale = min(max_width/width,
        -- max_height/height, 1) and floor(scale * side); the short side's box
        -- is floored like the old width cap, so the export scale is the same
        -- short-side ratio the analysis models (banding.export_scale).
        local long_side = math.max(image.width, image.height)
        if long_side > EXPORT_MAX_SIDE then
          local scale = EXPORT_MAX_SIDE / long_side
          if image.width >= image.height then
            format.max_width = EXPORT_MAX_SIDE
            format.max_height = math.max(1, math.floor(image.height * scale))
          else
            format.max_width = math.max(1, math.floor(image.width * scale))
            format.max_height = EXPORT_MAX_SIDE
          end
        else
          format.max_width = image.width
          format.max_height = image.height
        end

        local base_name = image.filename:match("(.+)%..+$") or image.filename
        local safe_name = df.sanitize_filename(base_name)
        local filename = export_dir .. "/" .. safe_name .. ".tif"

        dt.print(string.format(_("Exporting (%d/%d): %s"), i, #images, image.filename))
        local success = format:write_image(image, filename, false)

        if success then
          table.insert(exported_files, filename)
          filename_to_image[safe_name] = image
          -- Record the original source path so the temp folder isn't anonymous:
          -- image.path is the directory holding the original raw/file.
          source_paths[safe_name] = image.path .. "/" .. image.filename
        else
          dt.print(string.format(_("  Failed to export: %s"), image.filename))
        end
      end
    end)

    -- Always restore the export profile preferences
    dt.preferences.write("darktable", "plugins/lighttable/export/icctype", "integer", saved_icctype)
    dt.preferences.write("darktable", "plugins/lighttable/export/iccprofile", "string", saved_iccprofile or "")

    -- Always restore the temporarily-disabled modules (continuous edit)
    restore_xmps(restore_records)

    if not export_ok then
      dt.print(string.format(_("Export failed: %s"), tostring(export_err)))
      return nil, nil, nil
    end

    dt.print(string.format(_("Export complete: %d of %d images exported"), #exported_files, #images))

    if #exported_files == 0 then
      dt.print(_("No files exported, aborting"))
      return nil, nil, nil
    end

    fresh_export = true
  end   -- fresh export

  -- Write per-image EXIF exposure params for cross-frame compensation
  local exif_file = export_dir .. "/exif_params.txt"
  local ef = io.open(exif_file, "w")
  if ef then
    -- Force dots as decimal separators regardless of system locale
    local function fmt_float(val)
      return (string.format("%.6f", val or 0):gsub(",", "."))
    end
    -- free-text EXIF (camera/lens names) must not break the |-separated line
    local function fmt_text(val)
      return ((val or ""):gsub("[|\r\n]", " "))
    end
    for safe_name, image in pairs(filename_to_image) do
      -- camera/lens/focal are rig provenance for the session (strings last)
      ef:write(string.format("%s|exposure=%s|aperture=%s|iso=%s|focal=%s|camera=%s|lens=%s\n",
        safe_name,
        fmt_float(image.exif_exposure),
        fmt_float(image.exif_aperture),
        fmt_float(image.exif_iso),
        fmt_float(image.exif_focal_length),
        fmt_text(image.exif_model),
        fmt_text(image.exif_lens)))
    end
    ef:close()
  else
    dlog.msg(dlog.warn, "export_and_detect",
      "Could not write exif_params.txt; Python will read EXIF from the exports")
  end

  -- Each frame's base / current orientation (the XMPs are back to the user's
  -- state here), so the UI shows the frames as darktable does and knows the
  -- flip to write for a turn.
  write_orientation_state(export_dir, images)

  -- Write a manifest mapping each exported stem back to its original source
  -- file, so the temp export folder records where the frames came from.
  if not dtu.write_source_paths(export_dir, source_paths) then
    dlog.msg(dlog.warn, "export_and_detect", "Could not write source_paths.txt")
  elseif fresh_export then
    -- Record what each file was rendered from + index this dir, so the next run
    -- on the same selection can reuse it (only frames actually exported).
    local exported = {}
    for i, fr in ipairs(frames) do
      if filename_to_image[fr.stem] then exported[#exported + 1] = fr end
    end
    if not dtu.record_export(EXPORT_INDEX, export_dir, exported) then
      dlog.msg(dlog.warn, "export_and_detect", "Could not record export for reuse")
    end
  end

  -- Continuous edit: record the currently-applied params of any re-edited frame
  -- so Python can seed the debug UI from the XMP when no annotation sidecar
  -- survives (stem|negadoctor=<hex>|crop=<hex>; crop omitted when absent).
  if #applied_state > 0 then
    local as_file = export_dir .. "/applied_state.txt"
    local af = io.open(as_file, "w")
    if af then
      for i, st in ipairs(applied_state) do
        if st.negadoctor then
          local line = st.stem .. "|negadoctor=" .. st.negadoctor
          if st.crop then line = line .. "|crop=" .. st.crop end
          af:write(line .. "\n")
        end
      end
      af:close()
    else
      dlog.msg(dlog.warn, "export_and_detect",
        "Could not write applied_state.txt")
    end
  end

  local file_args = ""
  for i, image_file in ipairs(exported_files) do
    file_args = file_args .. ' "' .. image_file .. '"'
  end

  -- Rust path: the Rust binary runs the whole analysis itself (no Python);
  -- with --annotate-apply it seeds durable annotations, runs the analysis,
  -- opens the UI blocking, then persists durable annotations. The Python path
  -- stays for the AutoNegadoctor / AutoNegadoctor_Apply_From_Folder actions.
  local use_rust_pipeline = rust_ui and (debug_ui_mode or annotate_apply)
  local command
  if use_rust_pipeline then
    local rust_bin = rust_ui_binary()
    if not df.check_if_file_exists(rust_bin) then
      dt.print(string.format(
        _("Rust debug UI binary not found: %s (build with `cargo build --release --manifest-path auto_negadoctor_rs/Cargo.toml`)"),
        rust_bin))
      return nil, nil, nil
    end
    local rust_mode = annotate_apply and " --annotate-apply" or " --ui"
    command = string.format('"%s" --analyze%s%s', rust_bin, rust_mode, file_args)
    dt.print(string.format(_("Analyzing %d frame(s) with Rust..."), #exported_files))
  else
    local python_script = script_dir .. "auto_negadoctor.py"
    if not df.check_if_file_exists(python_script) then
      dt.print(string.format(_("Python script not found: %s"), python_script))
      return nil, nil, nil
    end
    -- annotate_apply implies the debug UI, but runs in the FOREGROUND (blocking)
    -- so we can read the applied_results.txt the UI writes when it closes.
    local debug_flag = (debug_ui_mode or annotate_apply) and " --debug-ui" or ""
    local annotate_flag = annotate_apply and " --annotate-apply" or ""
    command = string.format('%s -u "%s"%s%s%s',
                            dtu.python_command(script_dir),
                            python_script, debug_flag, annotate_flag, file_args)
    dt.print(string.format(_("Analyzing %d frame(s) with Python..."), #exported_files))
  end

  local log_file = export_dir .. "/processing.log"

  -- Debug-only (no apply): launch Python detached so darktable isn't blocked
  -- while the UI is open. The annotate+apply flow stays in the foreground.
  if debug_ui_mode and not annotate_apply then
    dt.print(_("Running negadoctor analysis in background..."))
    if dt.configuration.running_os == "windows" then
      local bat_file = export_dir .. "/run_debug.bat"
      local f = io.open(bat_file, "w")
      if not f then
        dt.print(_("Failed to write batch file for debug launch"))
        return nil, nil, nil
      end
      f:write(command .. ' > "' .. log_file .. '" 2>&1\n')
      f:close()
      -- VBScript launcher: window style 0 = hidden, False = don't wait (fire and forget)
      local vbs_file = export_dir .. "/run_debug.vbs"
      local fv = io.open(vbs_file, "w")
      if not fv then
        dt.print(_("Failed to write vbs launcher for debug launch"))
        return nil, nil, nil
      end
      fv:write('Set WshShell = CreateObject("WScript.Shell")\n')
      fv:write('WshShell.Run Chr(34) & "' .. bat_file .. '" & Chr(34), 0, False\n')
      fv:close()
      os.execute('wscript "' .. vbs_file .. '"')
    else
      os.execute(command .. ' > "' .. log_file .. '" 2>&1 &')
    end
    dt.print(string.format(_("Analysis started - debug UI will open when it finishes. Log: %s"), log_file))
    return nil, nil, nil
  end

  -- Foreground run with PROGRESS streaming
  local log_handle = io.open(log_file, "w")
  if log_handle then
    log_handle:write("COMMAND: " .. dtu.shell_command(command .. " 2>&1") .. "\n")
    log_handle:flush()
  end
  local pipe = io.popen(dtu.shell_command(command .. " 2>&1"))
  if not pipe then
    if log_handle then log_handle:close() end
    dt.print(_("Failed to launch Python process"))
    return nil, nil, nil
  end
  for line in pipe:lines() do
    if log_handle then log_handle:write(line .. "\n"); log_handle:flush() end
    local done, total = line:match("^PROGRESS|([%d%.]+)|([%d%.]+)")
    if done then
      local d, t = tonumber(done), tonumber(total)
      local pct = (t and t > 0) and math.floor(100 * d / t + 0.5) or 0
      pct = math.max(0, math.min(100, pct))
      dt.print(string.format(_("Negadoctor analysis: %d%% done..."), pct))
    elseif annotate_apply and line:match("apply mode") then
      dt.print(_("Annotate in the debug UI, then CLOSE it to apply your changes..."))
    end
  end
  if log_handle then log_handle:close() end
  local pipe_status = {pipe:close()}
  local ok   = pipe_status[1]
  local code = pipe_status[3]
  local exit_code = code or 0
  local result = (ok or exit_code == 0) and 0 or exit_code

  if result ~= 0 then
    dtu.append_launch_diagnostics(log_file, script_dir)
    dt.print(string.format(_("Negadoctor analysis failed with code: %d. Check log: %s"), result, log_file))
    return nil, nil, nil
  end

  dt.print(string.format(_("Negadoctor analysis completed. Log: %s"), log_file))

  -- Vignette (roll-wide lens correction) always comes from negadoctor_results.txt
  local results_file = export_dir .. "/negadoctor_results.txt"
  local nega_results, vignette = parse_nega_results(results_file)
  if not nega_results then
    dt.print(_("Failed to parse negadoctor results, aborting"))
    return nil, nil, nil, nil
  end

  -- In annotate+apply mode the per-frame params/crop come from the UI's
  -- applied_results.txt (the user's corrections over the auto analysis). It may
  -- be absent when the user closed without choosing "apply" in the finish
  -- dialog; still return export_dir so the caller can read close_choices.txt.
  if annotate_apply then
    local applied = parse_applied_results(export_dir .. "/applied_results.txt")
    return applied, filename_to_image, export_dir, vignette
  end

  return nega_results, filename_to_image, export_dir, vignette
end

-- ===================================================================
-- Entry points
-- ===================================================================

-- Unified continuous-edit action. Always: export + analyze + open the debug UI
-- BLOCKING (continuous-edit / clean-export path, no abort on already-inverted
-- frames). On close the UI's finish dialog decides what happens: if "apply" is
-- checked, write the user's corrections (auto where none) into the XMPs -
-- vignette (lens), crop, and negadoctor as a NEW history item; if "delete temp"
-- is checked, remove the temp folder.
local function export_and_edit(rust_ui)
  dlog.log_level(dlog.info)
  math.randomseed(os.time() + os.clock() * 1000)

  local images = dt.gui.selection()

  if #images == 0 then
    dt.print(_("No images selected"))
    return
  end

  -- annotate_apply = true: blocking foreground run; results (if the user chose
  -- to apply) come from the UI's applied_results.txt on close.
  local applied_results, filename_to_image, export_dir, vignette =
    export_and_detect(images, false, true, rust_ui)
  if not export_dir then
    return   -- export / analysis / launch failed
  end

  local choices = parse_close_choices(export_dir)
  local do_apply = choices and choices.apply
  local do_delete = choices and choices.delete_temp

  if not do_apply then
    dt.print(_("Debug UI closed without applying - nothing written to darktable"))
  elseif not applied_results then
    dt.print(_("Apply was chosen but the UI produced no results - nothing applied"))
    do_apply = false
  end

  if do_apply then
    local stats = { applied = 0, failed = 0, cropped = 0, crop_failed = 0,
                    lens_applied = 0, lens_kept = 0, turned = 0, orient_skipped = 0 }
    -- scanner rolls only (the UI writes it with applied_results.txt)
    local banding = parse_banding_results(export_dir .. "/" .. BANDING_RESULTS)

    for idx, result_data in ipairs(applied_results) do
    if result_data.status == "success" then
      local original_image = filename_to_image[result_data.filename]
      if original_image then
        dt.print(string.format(_("Applying annotated negadoctor to %s..."), original_image.filename))
        apply_frame_results(original_image, result_data, vignette, stats, banding)
      else
        stats.failed = stats.failed + 1
        dt.print(string.format(_("Warning: Could not find original image for %s"), result_data.filename))
      end
    end
  end

    dt.print(string.format(
      _("Applied: %d negadoctor, %d cropped, %d turned, %d failed; lens: %d applied, %d kept%s%s"),
      stats.applied, stats.cropped, stats.turned, stats.failed + stats.crop_failed,
      stats.lens_applied, stats.lens_kept,
      stats.orient_skipped > 0 and string.format(
        _("; %d NOT turned/cropped (orientation changed in darktable)"), stats.orient_skipped) or "",
      banding_summary(banding, stats)))
  end

  if do_delete then
    df.rmdir(export_dir)
    dlog.msg(dlog.info, "export_and_edit", "Removed temp dir: " .. export_dir)
    dt.print(string.format(_("Removed temp folder: %s"), export_dir))
  else
    dt.print(string.format(_("Temp folder kept: %s"), export_dir))
  end
end

-- Mode 6: apply annotations from a SAVED ground-truth folder (no export/analyze).
-- Pops a native folder picker (in the debug UI), opens the UI on the chosen
-- folder in apply mode so the user can review, and on close applies the saved
-- annotations (auto-detection where a frame has none) to the selected images:
-- vignette (lens), crop, and negadoctor as a NEW history item. The folder must
-- hold the saved session (`*_debug_nega.json` + `*_annotations.json` +
-- `negadoctor_results.txt`); its TIFFs may live at the roll root (one level up).
local function export_apply_from_folder(rust_ui)
  dlog.log_level(dlog.info)
  math.randomseed(os.time() + os.clock() * 1000)

  local images = dt.gui.selection()
  if #images == 0 then
    dt.print(_("No images selected"))
    return
  end

  -- Map selected images by sanitized stem (the key applied_results.txt uses).
  local filename_to_image = {}
  for i, image in ipairs(images) do
    local base_name = image.filename:match("(.+)%..+$") or image.filename
    filename_to_image[df.sanitize_filename(base_name)] = image
  end

  local command
  if rust_ui then
    local rust_bin = rust_ui_binary()
    if not df.check_if_file_exists(rust_bin) then
      dt.print(string.format(
        _("Rust debug UI binary not found: %s (build with `cargo build --release --manifest-path auto_negadoctor_rs/Cargo.toml`)"),
        rust_bin))
      return
    end
    command = string.format('"%s" --choose-dir --apply', rust_bin)
  else
    local debug_ui_script = script_dir .. "debug_ui.py"
    if not df.check_if_file_exists(debug_ui_script) then
      dt.print(string.format(_("Debug UI script not found: %s"), debug_ui_script))
      return
    end
    -- Launch the debug UI directly (no analysis): --choose-dir pops a native
    -- folder picker and echoes CHOSEN_DIR|<path>; --apply writes
    -- applied_results.txt into that folder on close. Foreground/blocking so we
    -- can read the results back.
    command = string.format(
      '%s -u "%s" --choose-dir --apply',
      dtu.python_command(script_dir), debug_ui_script)
  end
  dt.print(_("Pick the ground-truth folder, review in the debug UI, then CLOSE it to apply..."))

  local chosen_dir = nil
  local pipe = io.popen(dtu.shell_command(command .. " 2>&1"))
  if not pipe then
    dt.print(_("Failed to launch debug UI"))
    return
  end
  for line in pipe:lines() do
    local d = line:match("^CHOSEN_DIR|(.*)$")
    if d then
      chosen_dir = (d ~= "") and d or nil
    end
  end
  pipe:close()

  if not chosen_dir then
    dt.print(_("Apply-from-folder cancelled (no folder chosen)"))
    return
  end

  -- Vignette (roll-wide) from the folder's saved negadoctor_results.txt; the
  -- per-frame params + crop from the UI's applied_results.txt.
  local nega_unused, vignette = parse_nega_results(chosen_dir .. "/negadoctor_results.txt")
  local applied_results = parse_applied_results(chosen_dir .. "/applied_results.txt")
  if not applied_results then
    dt.print(string.format(_("No applied results in %s (UI closed without producing them) - nothing applied"), chosen_dir))
    return
  end

  local stats = { applied = 0, failed = 0, cropped = 0, crop_failed = 0,
                  lens_applied = 0, lens_kept = 0, turned = 0, orient_skipped = 0,
                  skipped = 0 }
  local banding = parse_banding_results(chosen_dir .. "/" .. BANDING_RESULTS)

  for idx, result_data in ipairs(applied_results) do
    if result_data.status == "success" then
      local original_image = filename_to_image[result_data.filename]
      if original_image then
        dt.print(string.format(_("Applying saved annotations to %s..."), original_image.filename))
        apply_frame_results(original_image, result_data, vignette, stats, banding)
      else
        -- a frame in the folder that isn't in the current selection
        stats.skipped = stats.skipped + 1
      end
    end
  end

  dt.print(string.format(
    _("Apply-from-folder complete: %d negadoctor, %d cropped, %d turned, %d failed; lens: %d applied, %d kept; %d not selected%s%s"),
    stats.applied, stats.cropped, stats.turned, stats.failed + stats.crop_failed,
    stats.lens_applied, stats.lens_kept, stats.skipped,
    stats.orient_skipped > 0 and string.format(
      _("; %d NOT turned/cropped (orientation changed in darktable)"), stats.orient_skipped) or "",
    banding_summary(banding, stats)))
end

-- Mode 4: remove the apply-flow modules (negadoctor + crop + lens/vignette)
-- from the history of all selected frames, for a clean re-run. This strips ALL
-- crop and lens entries too, so a manually-set crop or lens distortion/TCA
-- correction would also be removed (re-apply it afterwards if needed). Of the
-- flip (orientation) entries only OURS go (marked by dt_flip), so the frame
-- returns to the orientation it had before auto_negadoctor turned it; of the
-- exposure entries only our scanner-banding instances (PATTERN_NAME R/G/B), with
-- their rasterfile instances (the mask files next to the scanner files stay),
-- and a retired drawn instance (multi_name BANDING_NAME) with its forms.
local REMOVE_OPS = { negadoctor = true, crop = true, lens = true,
                     flip = nflip.is_marked, exposure = is_banding_or_pattern,
                     rasterfile = is_pattern_entry }

-- After our banding exposure entries were removed (remove_modules_in_place's
-- cleanup): our forms carried into later masks snapshots go too (a retouch
-- applied after ours carried them), and the iop_order_list pair of each
-- instance of ours that no entry uses any more.
local function drop_banding_leftovers(xmp_content, removed)
  xmp_content = dtu.drop_masks_rows(xmp_content, is_banding_row)
  local used = { exposure = {}, rasterfile = {} }
  for i, e in ipairs(scan_history_entries(xmp_content)) do
    if used[e.operation] then
      used[e.operation][tonumber(e.text:match('darktable:multi_priority="(%d+)"')) or 0] = true
    end
  end
  for i, e in ipairs(removed) do
    if used[e.operation] then
      local prio = tonumber(e.text:match('darktable:multi_priority="(%d+)"')) or 0
      if not used[e.operation][prio] then
        xmp_content = dtu.remove_instance_from_iop_order(xmp_content, e.operation, prio)
      end
    end
  end
  return xmp_content
end

local function remove_negadoctor_selected()
  dlog.log_level(dlog.info)
  math.randomseed(os.time() + os.clock() * 1000)

  local images = dt.gui.selection()

  if #images == 0 then
    dt.print(_("No images selected"))
    return
  end

  local stats = { removed = 0, none = 0, failed = 0,
                  negadoctor = 0, crop = 0, lens = 0, flip = 0, exposure = 0,
                  rasterfile = 0 }
  for i, image in ipairs(images) do
    local outcome, counts, error_msg = remove_modules_in_place(image, REMOVE_OPS,
                                                               drop_banding_leftovers)
    if outcome == "removed" then
      stats.removed = stats.removed + 1
      for op, n in pairs(counts or {}) do
        stats[op] = (stats[op] or 0) + n
      end
    elseif outcome == "none" then
      stats.none = stats.none + 1
    else
      stats.failed = stats.failed + 1
      dt.print(string.format(_("  *** FAILED to remove from %s: %s ***"),
        image.filename, error_msg or "Unknown error"))
    end
  end

  dt.print(string.format(
    _("Remove: %d frame(s) cleaned, %d had none, %d failed (entries: %d negadoctor, %d crop, %d lens, %d orientation, %d banding)"),
    stats.removed, stats.none, stats.failed,
    stats.negadoctor, stats.crop, stats.lens, stats.flip,
    stats.exposure + stats.rasterfile))
end

-- ===================================================================
-- Registration
-- ===================================================================

-- Open the calibration manager (tests/calibration_ui.py) in the background: it is
-- a long-lived window that queues runs as subprocesses, so darktable must not
-- block on it. Needs no selection.
local function open_calibration_ui()
  dlog.log_level(dlog.info)
  local script = script_dir .. "tests/calibration_ui.py"
  if not df.check_if_file_exists(script) then
    dt.print(string.format(_("Calibration UI not found: %s"), script))
    return
  end
  local temp_dir = os.getenv("TEMP") or os.getenv("TMP") or "/tmp"
  local scratch = temp_dir .. "/darktable_autonegadoctor_calibration_ui"
  df.mkdir(scratch)
  local log_file = scratch .. "/calibration_ui.log"
  local command = string.format('%s -u "%s"', dtu.python_command(script_dir), script)
  if dtu.launch_detached(command, scratch, log_file) then
    dt.print(string.format(_("Opening the negadoctor calibration manager (log: %s)"), log_file))
  else
    dt.print(_("Failed to launch the calibration manager"))
  end
end

local function destroy()
    dt.gui.libs.image.destroy_action("AutoNegadoctor_Calibration")
    pcall(dt.destroy_event, "AutoNegadoctor_Calibration", "shortcut")
    dt.gui.libs.image.destroy_action("AutoNegadoctor")
    dt.gui.libs.image.destroy_action("AutoNegadoctor_Apply_From_Folder")
    dt.gui.libs.image.destroy_action("AutoNegadoctor_Rust")
    dt.gui.libs.image.destroy_action("AutoNegadoctor_Rust_Apply_From_Folder")
    dt.gui.libs.image.destroy_action("AutoNegadoctor_Remove")
    -- pcall: darktable throws if the event is already gone (e.g. double-destroy on reload)
    pcall(dt.destroy_event, "AutoNegadoctor", "shortcut")
    pcall(dt.destroy_event, "AutoNegadoctor_Apply_From_Folder", "shortcut")
    pcall(dt.destroy_event, "AutoNegadoctor_Rust", "shortcut")
    pcall(dt.destroy_event, "AutoNegadoctor_Rust_Apply_From_Folder", "shortcut")
    pcall(dt.destroy_event, "AutoNegadoctor_Remove", "shortcut")
end

-- Unified continuous-edit action: export + analyze + open the debug UI
-- (blocking). On close a finish dialog asks whether to apply the annotations
-- (auto where none) into the XMPs and whether to delete the temp folder.
dt.gui.libs.image.register_action(
    "AutoNegadoctor",
    _("Auto negadoctor (edit in debug UI, apply on close)"),
    function() export_and_edit() end,
    _("Export, analyze the roll, and open the debug UI; on close choose whether to apply your annotations (negadoctor new history item, crop, vignette) and whether to delete the temp folder")
)

dt.register_event(
    "AutoNegadoctor",
    "shortcut",
    function(event, shortcut) export_and_edit() end,
    "AutoNegadoctor"
)

-- Mode 6: apply annotations from a SAVED ground-truth folder (no export/analyze).
-- Pops a native folder picker, opens the debug UI on it for review, and applies
-- the saved annotations (auto-detection where none) to the selected images.
dt.gui.libs.image.register_action(
    "AutoNegadoctor_Apply_From_Folder",
    _("Auto negadoctor apply from folder (saved annotations)"),
    function() export_apply_from_folder() end,
    _("Pick a saved ground-truth folder, review in the debug UI; on close apply its annotations (auto where none) to the selected images - negadoctor (new history item), crop and vignette")
)

dt.register_event(
    "AutoNegadoctor_Apply_From_Folder",
    "shortcut",
    function(event, shortcut) export_apply_from_folder() end,
    "AutoNegadoctor_Apply_From_Folder"
)

-- Rust debug UI variants: same continuous-edit and apply-from-folder flows,
-- but the analysis launches the standalone Rust viewer (auto_negadoctor_rs)
-- instead of Python's debug_ui.py. Set NEGA_RUST_UI to override the binary.
dt.gui.libs.image.register_action(
    "AutoNegadoctor_Rust",
    _("Auto negadoctor (Rust debug UI, apply on close)"),
    function() export_and_edit(true) end,
    _("Export, analyze the roll with Rust, and open the Rust debug UI; on close choose whether to apply your annotations (negadoctor new history item, crop, vignette) and whether to delete the temp folder")
)

dt.register_event(
    "AutoNegadoctor_Rust",
    "shortcut",
    function(event, shortcut) export_and_edit(true) end,
    "AutoNegadoctor_Rust"
)

dt.gui.libs.image.register_action(
    "AutoNegadoctor_Rust_Apply_From_Folder",
    _("Auto negadoctor Rust apply from folder (saved annotations)"),
    function() export_apply_from_folder(true) end,
    _("Pick a saved ground-truth folder, review it in the Rust debug UI; on close apply its annotations (auto where none) to the selected images - negadoctor (new history item), crop and vignette")
)

dt.register_event(
    "AutoNegadoctor_Rust_Apply_From_Folder",
    "shortcut",
    function(event, shortcut) export_apply_from_folder(true) end,
    "AutoNegadoctor_Rust_Apply_From_Folder"
)

-- Mode 4: remove the apply-flow modules (negadoctor + crop + lens/vignette)
-- from history (clean slate for re-runs)
dt.gui.libs.image.register_action(
    "AutoNegadoctor_Remove",
    _("Remove negadoctor + crop + vignette from history"),
    function() remove_negadoctor_selected() end,
    _("Strip negadoctor, crop and lens/vignette entries (and the orientation entries and scanner banding fix auto negadoctor added) from the selected images' history for a fresh run (also removes a manual crop or lens correction)")
)

dt.register_event(
    "AutoNegadoctor_Remove",
    "shortcut",
    function(event, shortcut) remove_negadoctor_selected() end,
    "AutoNegadoctor_Remove"
)

-- Calibration manager (configs / run queue / results + review), non-blocking.
dt.gui.libs.image.register_action(
    "AutoNegadoctor_Calibration",
    _("Auto negadoctor calibration manager"),
    function() open_calibration_ui() end,
    _("Open the negadoctor calibration manager: edit calibration configs, queue runs, browse results and review sessions (no selection needed)")
)

dt.register_event(
    "AutoNegadoctor_Calibration",
    "shortcut",
    function(event, shortcut) open_calibration_ui() end,
    "AutoNegadoctor_Calibration"
)

script_data.destroy = destroy

return script_data
