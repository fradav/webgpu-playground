@echo off
rem Build entry point. Runs the FAKE build (ShaderGen -> BuildRelease -> Fable).
rem   build.cmd                rem Default
rem   build.cmd -t ShaderGen   rem regenerate shaders only
setlocal
cd /d "%~dp0"
dotnet tool restore
if not exist paket.lock dotnet paket install
dotnet run --project Build.fsproj -- %*
