; Optional post-install hook for Windows NSIS installer:
; Prompts the user whether to register OvisKo as a Microsoft MarkItDown backend.
!macro NSIS_HOOK_POSTINSTALL
  MessageBox MB_YESNO|MB_ICONQUESTION \
    "Would you like to automatically register OvisKo (OvisOCR3-Ko) as a backend plugin for Microsoft MarkItDown?" \
    IDNO skip_markitdown
  nsExec::ExecToLog 'cmd /C "mkdir "%APPDATA%\ovisocr-ko" 2>nul & echo {"enabled":true,"endpoint":"http://127.0.0.1:7861/v1","model":"OvisOCR3-Ko"} > "%APPDATA%\ovisocr-ko\markitdown.json" & (where uv >nul 2>&1 && uv tool install --force --with git+https://github.com/avinist/OvisOCR-Ko markitdown || (where pip >nul 2>&1 && pip install --user markitdown git+https://github.com/avinist/OvisOCR-Ko))"'
  skip_markitdown:
!macroend
