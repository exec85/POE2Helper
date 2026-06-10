Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
baseDir = fso.GetParentFolderName(WScript.ScriptFullName)
pythonw = fso.BuildPath(baseDir, ".venv\Scripts\pythonw.exe")

If Not fso.FileExists(pythonw) Then
    MsgBox "Virtual environment not found. Run start.bat once first.", vbExclamation, "POE2Helper"
    WScript.Quit 1
End If

shell.CurrentDirectory = baseDir
command = """" & pythonw & """ -m grid_sorter.app"
shell.Run command, 0, False
