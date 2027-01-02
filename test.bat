@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set NO_PROXY=127.0.0.1,localhost
for %%T in (test_pipeline test_auto_fetch test_ai_insight test_extras test_generate test_chat test_app) do (
  echo === %%T
  .venv\Scripts\python.exe tests\%%T.py %* || goto :fail
)
echo.
for %%T in (test_samples test_arrange test_beats test_effects test_flex test_sounds test_qa_0150 test_sections test_loops test_pack test_choose test_quiet_drums test_qa_0180 test_qa_0220 test_qa_0221 test_drum_raw test_pb test_qa_0230 test_model_key test_tidy test_notation test_staff test_staff_range test_measure_drums test_adtof test_attack test_chord_ai test_fission test_hear test_open_ready test_open_screen test_top_bar test_note_values test_span_menu test_fx_panel test_export_plan test_split_plan test_cut_keeps test_drum_bits test_head_menu test_found test_chat_card test_ai_app test_tasks test_shorten test_info test_touch test_studio test_delete test_sheet_beats test_notes_ai test_sing test_lines test_parity_board) do (
  echo === %%T
  .venv\Scripts\python.exe tests\%%T.py || goto :fail
)
echo [OK] Regression tests passed. Check quality warnings above.
pause
exit /b 0
:fail
echo [ERROR] A test failed. See above.
pause
exit /b 1
