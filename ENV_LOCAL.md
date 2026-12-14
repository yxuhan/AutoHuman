# Windows Environment Setup

This guide covers the Windows PC running Unreal Engine 5.8.

## 1. Install Unreal Engine 5.8

Install **UE 5.8** from the [Epic Games Launcher](https://www.unrealengine.com/download). In the engine's **Options** menu, select **MetaHuman Creator Core Data** and complete the installation.

## 2. Install the C++ Build Prerequisites

```powershell
git clone https://github.com/yxuhan/AutoHuman.git
cd AutoHuman

.\tools\windows_setup\setup_autohuman_windows.cmd `
    -EnginePath 'D:\UE_5.8' <# Replace with your UE installation directory. #>
```

The script reuses compatible tools and installs missing MSVC, Windows SDK, .NET Framework SDK, and Visual C++ runtime components. It then compiles a temporary MetaHuman plugin to verify the build environment. A full Visual Studio IDE is unnecessary. Allow the administrator prompt when requested.

## 3. Create the UE Project

1. Open UE 5.8 and create a **Games > Blank > Blueprint** project.
2. Go to **Edit > Plugins** and enable **MetaHuman Creator**. Accept its required dependencies, then restart the editor.
