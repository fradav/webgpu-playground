module LSystemGrammar

open System

/// A validated L-system: a non-empty axiom and single-symbol production rules.
type Grammar =
    { Axiom: string
      Rules: Map<char, string> }

let defaultAxiom = "X"
let defaultRules = "F=FF; X=F+[[X]-X]-F[-FX]+X"

/// A named grammar together with the settings needed to display it.
type Preset =
    { Name: string
      Axiom: string
      Rules: string
      Depth: int
      Angle: float
      ReferenceJitter: bool }

/// The original tree preset.
let defaultPreset =
    { Name = "Tree"
      Axiom = defaultAxiom
      Rules = defaultRules
      Depth = 6
      Angle = 22.0
      ReferenceJitter = true }

/// Ready-to-use grammars. The classic presets disable the reference tree's
/// angle jitter so their canonical turns remain exact, and keep expansions
/// within the demo limits.
let presets =
    defaultPreset ::
        [ { Name = "Koch curve"
            Axiom = "F"
            Rules = "F=F+F--F+F"
            Depth = 4
            Angle = 60.0
            ReferenceJitter = false }
          { Name = "Koch snowflake"
            Axiom = "F--F--F"
            Rules = "F=F+F--F+F"
            Depth = 4
            Angle = 60.0
            ReferenceJitter = false }
          { Name = "Sierpinski triangle"
            Axiom = "FXF--FF--FF"
            Rules = "F=FF; X=--FXF++FXF++FXF--"
            Depth = 4
            Angle = 60.0
            ReferenceJitter = false }
          { Name = "Hilbert curve"
            Axiom = "A"
            Rules = "A=+BF-AFA-FB+; B=-AF+BFB+FA-"
            Depth = 4
            Angle = 90.0
            ReferenceJitter = false }
          { Name = "Dragon curve"
            Axiom = "FX"
            Rules = "X=X+YF+; Y=-FX-Y"
            Depth = 7
            Angle = 90.0
            ReferenceJitter = false }
          { Name = "Lévy C curve"
            Axiom = "F"
            Rules = "F=+F--F+"
            Depth = 7
            Angle = 45.0
            ReferenceJitter = false }
          { Name = "Bush"
            Axiom = "F"
            Rules = "F=FF+[+F-F-F]-[-F+F+F]"
            Depth = 4
            Angle = 22.5
            ReferenceJitter = false }
          { Name = "Koch island"
            Axiom = "F+F+F+F"
            Rules = "F=F+F-F-FF+F+F-F"
            Depth = 4
            Angle = 90.0
            ReferenceJitter = false }
        ]

let private entries (text: string) =
    text.Replace("->", "=").Replace("\r", "\n").Split([| ';'; '\n' |])
    |> Array.filter (fun entry -> entry.Trim().Length > 0)

/// Parses `symbol=replacement` rules separated by semicolons or newlines.
/// Both `=` and the common `->` notation are accepted. Whitespace around a
/// rule and its replacement is ignored; all other characters are symbols.
let parse (axiomText: string) (rulesText: string) : Result<Grammar, string> =
    let axiom = axiomText.Trim()
    if axiom.Length = 0 then
        Error "Axiom must contain at least one symbol."
    else
        let folder (rules, errors) (entry: string) =
            let separator = entry.IndexOf('=')
            if separator < 0 then
                rules, sprintf "Rule '%s' must use symbol=replacement." entry :: errors
            else
                let lhs = entry.Substring(0, separator).Trim()
                let replacement = entry.Substring(separator + 1).Trim()
                if lhs.Length <> 1 then
                    rules, sprintf "Rule left-hand side '%s' must be one symbol." lhs :: errors
                elif Map.containsKey lhs.[0] rules then
                    rules, sprintf "Rule '%c' is declared more than once." lhs.[0] :: errors
                else
                    Map.add lhs.[0] replacement rules, errors

        let rules, errors = entries rulesText |> Array.fold folder (Map.empty, [])
        if errors.IsEmpty then
            Ok { Axiom = axiom; Rules = rules }
        else
            Error (errors |> List.rev |> String.concat "\n")

/// Expands a validated grammar without imposing a particular symbol alphabet.
/// Unknown symbols are preserved, so turtle commands and future symbols can
/// coexist with user-defined productions. The capacity check is part of the
/// operation because an unbounded expansion would otherwise exhaust memory.
let expand (grammar: Grammar) generations maxSymbols : Result<uint32[], string> =
    if generations < 0 then
        Error "Generation count cannot be negative."
    elif maxSymbols <= 0 then
        Error "Symbol capacity must be positive."
    elif grammar.Axiom.Length > maxSymbols then
        Error (sprintf "Axiom exceeds the %d-symbol capacity." maxSymbols)
    else
        let mutable current = grammar.Axiom.ToCharArray()
        let mutable generation = 0
        let mutable failure = None

        while generation < generations && failure.IsNone do
            let next = ResizeArray<char>()
            let mutable index = 0
            while index < current.Length && failure.IsNone do
                let replacement =
                    match Map.tryFind current.[index] grammar.Rules with
                    | Some rule -> rule
                    | None -> string current.[index]

                for symbol in replacement do
                    if next.Count >= maxSymbols then
                        failure <-
                            Some (sprintf "Expansion exceeds the %d-symbol capacity at generation %d."
                                    maxSymbols (generation + 1))
                    else
                        next.Add symbol
                index <- index + 1

            if failure.IsNone then
                current <- next.ToArray()
            generation <- generation + 1

        match failure with
        | Some message -> Error message
        | None -> current |> Array.map (fun symbol -> uint32 (int symbol)) |> Ok
