// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

/// icarus-cli.exe: setup.py with the command line given, on this console (`icarus-cli --help` lists the options),
/// as `xestrata` on Linux: `icarus-cli chat` the chat in the console (chat.py), `icarus-cli monitor` the
/// monitor in the console (monitor.py), `icarus-cli images` image generation for an installed model
/// (tools/image/install.py, the window's Images ...), `icarus-cli gui` the window (icarus.exe beside it).
module Xestrata.Launcher.Cli

[<EntryPoint>]
let main argv =
    match Runtime.problem () with
    | Some why ->
        eprintfn "%s" why
        1
    | None ->
        match List.ofArray argv with
        | "chat" :: rest -> Setup.runOnConsole Places.chatPy rest
        | "monitor" :: rest -> Setup.runOnConsole Places.monitorPy rest
        | "images" :: rest -> Setup.runOnConsole Places.imageInstallPy rest
        | "gui" :: rest ->
            let si = System.Diagnostics.ProcessStartInfo(System.IO.Path.Combine(System.AppContext.BaseDirectory, "icarus.exe"))
            for a in rest do
                si.ArgumentList.Add a
            System.Diagnostics.Process.Start si |> ignore
            0
        | args -> Setup.runOnConsole Places.setupPy args
