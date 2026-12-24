// Static in-browser evaluator for the editable REPL shader.
//
// The editable file (repl/ReplShader.fs) is a small, eager F# subset: `let`
// bindings, the Wgsl.Dsl builders, literals and arithmetic. On a static host
// (GitHub Pages) there is no `dotnet fable` to recompile it, so this module
// parses that subset and evaluates it with the same Wgsl.Dsl / Wgsl.Backend
// packages the Fable build uses. The host page imports the compiled module
// next to the precompiled shader and swaps the pipeline without a server.
//
// Scope: the shader template and the edits the REPL's LLM produces (constants,
// expressions, uniforms, entry bodies). Full F# language features (matches,
// loops, structs, module functions) are not interpreted; use the local
// ReplServer for those.
module ReplInterpreter

open System
open Fable.Core
open Wgsl
open Wgsl.Dsl

// ---------------------------------------------------------------------------
// Small JS helpers (Fable-only; the module runs in the browser or Node)
// ---------------------------------------------------------------------------

[<Emit("parseFloat($0)")>]
let private parseFloat (s : string) : float = jsNative

[<Emit("parseInt($0, 10)")>]
let private parseInt (s : string) : int = jsNative

// ---------------------------------------------------------------------------
// Tokens and lines
// ---------------------------------------------------------------------------

type private TokKind =
    | TIdent of string
    | TNum of string
    | TStr of string
    | TSym of string

type private Token = { Kind : TokKind; Line : int }

type private Line = { Indent : int; Text : string; Number : int }

exception private ShaderError of string * int

let private failAt (line : int) (msg : string) : 'a = raise (ShaderError(msg, line))

let private isDigit (c : char) = c >= '0' && c <= '9'
let private isLetter (c : char) = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c = '_'
let private isIdentChar (c : char) = isLetter c || isDigit c || c = '\''
let private isSpace (c : char) = c = ' ' || c = '\t' || c = '\n' || c = '\r'

let private scanNumber (src : string) (start : int) : int =
    let n = src.Length
    let mutable i = start
    if i < n && src.[i] = '-' then i <- i + 1
    while i < n && isDigit src.[i] do i <- i + 1
    if i < n && src.[i] = '.' then
        i <- i + 1
        while i < n && isDigit src.[i] do i <- i + 1
    if i < n && (src.[i] = 'e' || src.[i] = 'E') then
        let save = i
        i <- i + 1
        if i < n && (src.[i] = '+' || src.[i] = '-') then i <- i + 1
        let digitsStart = i
        while i < n && isDigit src.[i] do i <- i + 1
        if i = digitsStart then i <- save
    if i < n && (src.[i] = 'u' || src.[i] = 'f' || src.[i] = 'L') then i <- i + 1
    i

let private tokenize (src : string) : Token list =
    let n = src.Length
    let tokens = ResizeArray<Token>()
    let mutable i = 0
    let mutable line = 1
    let mutable hadSpace = true
    let add kind tokLine = tokens.Add { Kind = kind; Line = tokLine }
    while i < n do
        let c = src.[i]
        if c = '\n' then
            line <- line + 1
            i <- i + 1
            hadSpace <- true
        elif isSpace c then
            i <- i + 1
            hadSpace <- true
        elif c = '/' && i + 1 < n && src.[i + 1] = '/' then
            while i < n && src.[i] <> '\n' do i <- i + 1
        elif c = '(' && i + 1 < n && src.[i + 1] = '*' then
            let mutable depth = 1
            i <- i + 2
            while i < n && depth > 0 do
                if i + 1 < n && src.[i] = '(' && src.[i + 1] = '*' then
                    depth <- depth + 1
                    i <- i + 2
                elif i + 1 < n && src.[i] = '*' && src.[i + 1] = ')' then
                    depth <- depth - 1
                    i <- i + 2
                elif src.[i] = '\n' then
                    line <- line + 1
                    i <- i + 1
                else
                    i <- i + 1
        elif c = '"' then
            let sb = ResizeArray<char>()
            i <- i + 1
            let mutable closed = false
            while i < n && not closed do
                let d = src.[i]
                if d = '\\' && i + 1 < n then
                    let e = src.[i + 1]
                    match e with
                    | 'n' -> sb.Add '\n'
                    | 't' -> sb.Add '\t'
                    | 'r' -> sb.Add '\r'
                    | '"' -> sb.Add '"'
                    | '\\' -> sb.Add '\\'
                    | _ -> sb.Add e
                    i <- i + 2
                elif d = '"' then
                    closed <- true
                    i <- i + 1
                elif d = '\n' then
                    line <- line + 1
                    sb.Add d
                    i <- i + 1
                else
                    sb.Add d
                    i <- i + 1
            add (TStr (String(sb.ToArray()))) line
            hadSpace <- false
        elif isDigit c then
            let endPos = scanNumber src i
            add (TNum (src.Substring(i, endPos - i))) line
            i <- endPos
            hadSpace <- false
        elif c = '-' && i + 1 < n && isDigit src.[i + 1] then
            // F# lexical rule: `f -1.0` applies f to a negative literal,
            // while `a - 1.0` / `a-1.0` subtract. A negative literal starts
            // after whitespace or after a token that cannot end an operand.
            let previousEndsOperand =
                tokens.Count > 0
                && (match tokens.[tokens.Count - 1].Kind with
                    | TIdent _ | TNum _ | TStr _ -> true
                    | TSym ")" | TSym "]" -> true
                    | _ -> false)
            if hadSpace || not previousEndsOperand then
                let endPos = scanNumber src i
                add (TNum (src.Substring(i, endPos - i))) line
                i <- endPos
                hadSpace <- false
            else
                add (TSym "-") line
                i <- i + 1
                hadSpace <- false
        elif isLetter c then
            let start = i
            while i < n && isIdentChar src.[i] do i <- i + 1
            add (TIdent (src.Substring(start, i - start))) line
            hadSpace <- false
        else
            let two = if i + 1 < n then src.Substring(i, 2) else ""
            let sym =
                match two with
                | "->" | "<=" | ">=" | "<>" | "&&" | "||" | "|>" | "::" | ":=" | "<-" | ".." -> two
                | _ -> string c
            add (TSym sym) line
            i <- i + (if sym.Length = 2 then 2 else 1)
            hadSpace <- false
    tokens.Add { Kind = TSym "<eof>"; Line = line }
    tokens |> Seq.toList

/// Remove line and block comments while preserving strings and newlines.
let private stripComments (src : string) : string =
    let sb = ResizeArray<char>()
    let n = src.Length
    let mutable i = 0
    let mutable inString = false
    let mutable blockDepth = 0
    while i < n do
        let c = src.[i]
        if inString then
            sb.Add c
            if c = '\\' && i + 1 < n then
                sb.Add src.[i + 1]
                i <- i + 2
            elif c = '"' then
                inString <- false
                i <- i + 1
            else
                i <- i + 1
        elif blockDepth > 0 then
            if i + 1 < n && c = '(' && src.[i + 1] = '*' then
                blockDepth <- blockDepth + 1
                i <- i + 2
            elif i + 1 < n && c = '*' && src.[i + 1] = ')' then
                blockDepth <- blockDepth - 1
                i <- i + 2
            elif c = '\n' then
                sb.Add c
                i <- i + 1
            else
                i <- i + 1
        elif i + 1 < n && c = '/' && src.[i + 1] = '/' then
            while i < n && src.[i] <> '\n' do i <- i + 1
        elif i + 1 < n && c = '(' && src.[i + 1] = '*' then
            blockDepth <- 1
            i <- i + 2
        elif c = '"' then
            inString <- true
            sb.Add c
            i <- i + 1
        else
            sb.Add c
            i <- i + 1
    String(sb.ToArray())

let private prepareLines (source : string) : Line list =
    let cleaned = stripComments source
    let rawLines = cleaned.Replace("\r\n", "\n").Replace("\r", "\n").Split('\n')
    let lines = ResizeArray<Line>()
    for idx in 0 .. rawLines.Length - 1 do
        let raw = rawLines.[idx]
        let mutable indent = 0
        let mutable j = 0
        while j < raw.Length && (raw.[j] = ' ' || raw.[j] = '\t') do
            indent <- indent + (if raw.[j] = '\t' then 4 else 1)
            j <- j + 1
        let text = raw.Substring(j).TrimEnd()
        if text.Trim().Length > 0 then
            lines.Add { Indent = indent; Text = text; Number = idx + 1 }
    Seq.toList lines

// ---------------------------------------------------------------------------
// Expression parser
// ---------------------------------------------------------------------------

type private Expr =
    | ENum of string
    | EStr of string
    | EIdent of string list
    | EApp of Expr * Expr
    | EBin of string * Expr * Expr
    | EUnary of string * Expr
    | ETuple of Expr list
    | EUnit

type private Parser(tokens : Token list) =
    let arr = List.toArray tokens
    let mutable pos = 0
    member _.Peek = arr.[pos]
    member _.Next() =
        let t = arr.[pos]
        pos <- pos + 1
        t
    member _.IsEnd =
        match arr.[pos].Kind with
        | TSym "<eof>" -> true
        | _ -> false
    member _.Skip() = pos <- pos + 1

let private expectSym (p : Parser) (s : string) =
    let t = p.Next()
    match t.Kind with
    | TSym s' when s' = s -> ()
    | _ -> failAt t.Line (sprintf "expected '%s'" s)

let private isAtomStart (t : Token) =
    match t.Kind with
    | TNum _ | TStr _ | TIdent _ -> true
    | TSym "(" -> true
    | _ -> false

let rec private parseExpr (p : Parser) : Expr = parseOr p

and private parseOr (p : Parser) : Expr =
    let mutable left = parseAnd p
    while (match p.Peek.Kind with TSym "||" -> true | _ -> false) do
        p.Skip()
        left <- EBin("||", left, parseAnd p)
    left

and private parseAnd (p : Parser) : Expr =
    let mutable left = parseCmp p
    while (match p.Peek.Kind with TSym "&&" -> true | _ -> false) do
        p.Skip()
        left <- EBin("&&", left, parseCmp p)
    left

and private parseCmp (p : Parser) : Expr =
    let mutable left = parseAdd p
    while (match p.Peek.Kind with TSym "=" | TSym "<>" | TSym "<" | TSym ">" | TSym "<=" | TSym ">=" -> true | _ -> false) do
        let op = match p.Next().Kind with TSym s -> s | _ -> ""
        left <- EBin(op, left, parseAdd p)
    left

and private parseAdd (p : Parser) : Expr =
    let mutable left = parseMul p
    while (match p.Peek.Kind with TSym "+" | TSym "-" -> true | _ -> false) do
        let op = match p.Next().Kind with TSym s -> s | _ -> ""
        left <- EBin(op, left, parseMul p)
    left

and private parseMul (p : Parser) : Expr =
    let mutable left = parseUnary p
    while (match p.Peek.Kind with TSym "*" | TSym "/" -> true | _ -> false) do
        let op = match p.Next().Kind with TSym s -> s | _ -> ""
        left <- EBin(op, left, parseUnary p)
    left

and private parseUnary (p : Parser) : Expr =
    match p.Peek.Kind with
    | TSym "-" ->
        p.Skip()
        EUnary("-", parseUnary p)
    | TSym "!" ->
        p.Skip()
        EUnary("!", parseUnary p)
    | _ -> parseApp p

and private parseApp (p : Parser) : Expr =
    let mutable acc = parseAtom p
    while isAtomStart p.Peek do
        acc <- EApp(acc, parseAtom p)
    acc

and private parseAtom (p : Parser) : Expr =
    let t = p.Next()
    match t.Kind with
    | TNum s -> ENum s
    | TStr s -> EStr s
    | TIdent s ->
        let mutable path = [ s ]
        while (match p.Peek.Kind with TSym "." -> true | _ -> false) do
            p.Skip()
            match p.Peek.Kind with
            | TIdent n ->
                p.Skip()
                path <- path @ [ n ]
            | _ -> failAt t.Line "expected an identifier after '.'"
        EIdent path
    | TSym "(" ->
        if (match p.Peek.Kind with TSym ")" -> true | _ -> false) then
            p.Skip()
            EUnit
        else
            let first = parseExpr p
            if (match p.Peek.Kind with TSym "," -> true | _ -> false) then
                let items = ResizeArray<Expr>()
                items.Add first
                while (match p.Peek.Kind with TSym "," -> true | _ -> false) do
                    p.Skip()
                    items.Add(parseExpr p)
                expectSym p ")"
                ETuple(Seq.toList items)
            else
                expectSym p ")"
                first
    | _ -> failAt t.Line "unexpected token in expression"

/// Parse an expression and allow only closing ')' tokens to remain (they close
/// an enclosing m.Entry(...) call).
let private parseWholeExpr (tokens : Token list) (line : int) : Expr =
    let p = Parser(tokens)
    let expr = parseExpr p
    while (match p.Peek.Kind with TSym ")" -> true | _ -> false) do p.Skip()
    if not p.IsEnd then failAt line "unexpected trailing tokens in expression"
    expr

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

type private Value =
    | VFloat of float
    | VInt of int
    | VUInt of uint32
    | VBool of bool
    | VString of string
    | VE of E
    | VCType of CType
    | VShader of Shader
    | VModule of CModule
    | VUnit
    | VTuple of Value list
    | VFun of (Value -> Value)

let private apply (fn : Value) (arg : Value) : Value =
    match fn with
    | VFun f -> f arg
    | _ -> failwith "expected a function"

let private expectString (what : string) (v : Value) : string =
    match v with
    | VString s -> s
    | _ -> failwithf "%s expects a string" what

let private expectType (what : string) (v : Value) : CType =
    match v with
    | VCType t -> t
    | _ -> failwithf "%s expects a CType" what

let private expectE (what : string) (v : Value) : E =
    match v with
    | VE e -> e
    | _ -> failwithf "%s expects an expression" what

let private expectTuple (what : string) (n : int) (v : Value) : Value list =
    match v with
    | VTuple xs when xs.Length = n -> xs
    | _ -> failwithf "%s expects %d arguments" what n

let private unary (what : string) (fn : E -> E) : Value =
    VFun(fun v -> VE(fn (expectE what v)))

let private binary (what : string) (fn : E -> E -> E) : Value =
    VFun(fun a -> VFun(fun b -> VE(fn (expectE what a) (expectE what b))))

let private ternary (what : string) (fn : E -> E -> E -> E) : Value =
    VFun(fun a ->
        VFun(fun b ->
            VFun(fun c -> VE(fn (expectE what a) (expectE what b) (expectE what c)))))

let private numberValue (v : Value) : float option =
    match v with
    | VFloat x -> Some x
    | VInt x -> Some(float x)
    | VUInt x -> Some(float x)
    | _ -> None

let private memberFunction (sh : Shader) (name : string) : Value =
    match name with
    | "Uniform" ->
        VFun(fun args ->
            match expectTuple "m.Uniform" 2 args with
            | [ VString n; t ] -> VE(sh.Uniform(n, expectType "m.Uniform" t))
            | _ -> failwith "m.Uniform expects (name, type)")
    | "Input" ->
        VFun(fun args ->
            match expectTuple "m.Input" 2 args with
            | [ VString n; t ] -> VE(sh.Input(n, expectType "m.Input" t))
            | _ -> failwith "m.Input expects (semantic, type)")
    | "Declare" ->
        VFun(fun args ->
            match expectTuple "m.Declare" 2 args with
            | [ VString n; e ] -> VE(sh.Declare(n, expectE "m.Declare" e))
            | _ -> failwith "m.Declare expects (name, expression)")
    | "WriteOut" ->
        VFun(fun args ->
            match expectTuple "m.WriteOut" 3 args with
            | [ VString n; t; e ] ->
                sh.WriteOut(n, expectType "m.WriteOut" t, expectE "m.WriteOut" e)
                VUnit
            | _ -> failwith "m.WriteOut expects (semantic, type, expression)")
    | "Build" ->
        VFun(fun _ -> VModule(sh.Build()))
    | _ -> failwithf "[repl] unsupported shader member m.%s" name

let private builtins : Map<string, Value> =
    let entries : (string * Value) list =
        [
            "f", VFun(fun v ->
                match v with
                | VFloat x -> VE(Dsl.f x)
                | VInt x -> VE(Dsl.f (float x))
                | _ -> failwith "f expects a number")
            "i", VFun(fun v ->
                match v with
                | VInt x -> VE(Dsl.i x)
                | VFloat x -> VE(Dsl.i (int x))
                | _ -> failwith "i expects an integer")
            "u", VFun(fun v ->
                match v with
                | VUInt x -> VE(Dsl.u x)
                | VInt x -> VE(Dsl.u (uint32 x))
                | VFloat x -> VE(Dsl.u (uint32 x))
                | _ -> failwith "u expects an unsigned integer")
            "b", VFun(fun v ->
                match v with
                | VBool x -> VE(Dsl.b x)
                | _ -> failwith "b expects a boolean")
            "vec2E", VFun(fun a -> VFun(fun b -> VE(Dsl.vec2E (expectE "vec2E" a) (expectE "vec2E" b))))
            "vec3E", VFun(fun a -> VFun(fun b -> VFun(fun c -> VE(Dsl.vec3E (expectE "vec3E" a) (expectE "vec3E" b) (expectE "vec3E" c)))))
            "vec4E", VFun(fun a -> VFun(fun b -> VFun(fun c -> VFun(fun d -> VE(Dsl.vec4E (expectE "vec4E" a) (expectE "vec4E" b) (expectE "vec4E" c) (expectE "vec4E" d))))))
            "v2all", VFun(fun v -> match numberValue v with Some x -> VE(Dsl.v2all x) | None -> failwith "v2all expects a number")
            "v3all", VFun(fun v -> match numberValue v with Some x -> VE(Dsl.v3all x) | None -> failwith "v3all expects a number")
            "v4all", VFun(fun v -> match numberValue v with Some x -> VE(Dsl.v4all x) | None -> failwith "v4all expects a number")
            "sin", unary "sin" Dsl.sin
            "cos", unary "cos" Dsl.cos
            "sqrt", unary "sqrt" Dsl.sqrt
            "abs", unary "abs" Dsl.abs
            "floor", unary "floor" Dsl.floor
            "fract", unary "fract" Dsl.fract
            "exp", unary "exp" Dsl.exp
            "log", unary "log" Dsl.log
            "normalize", unary "normalize" Dsl.normalize
            "length", unary "length" Dsl.length
            "pow", binary "pow" Dsl.pow
            "maxE", binary "maxE" Dsl.maxE
            "minE", binary "minE" Dsl.minE
            "dot", binary "dot" Dsl.dot
            "cross", binary "cross" Dsl.cross
            "lerp", ternary "lerp" Dsl.lerp
            "clamp", ternary "clamp" Dsl.clamp
            "smoothstep", ternary "smoothstep" Dsl.smoothstep
            "reflect", binary "reflect" Dsl.reflect
            "condE", ternary "condE" Dsl.condE
            "eq", binary "eq" Dsl.eq
            "neq", binary "neq" Dsl.neq
            "lt", binary "lt" Dsl.lt
            "le", binary "le" Dsl.le
            "gt", binary "gt" Dsl.gt
            "ge", binary "ge" Dsl.ge
            "andL", binary "andL" Dsl.andL
            "orL", binary "orL" Dsl.orL
            "notL", unary "notL" Dsl.notL
            "x", unary "x" Dsl.x
            "y", unary "y" Dsl.y
            "z", unary "z" Dsl.z
            "w", unary "w" Dsl.w
            "xy", unary "xy" Dsl.xy
            "xyz", unary "xyz" Dsl.xyz
            "xyzw", unary "xyzw" Dsl.xyzw
            "add", binary "add" Dsl.add
            "sub", binary "sub" Dsl.sub
            "mul", binary "mul" Dsl.mul
            "div", binary "div" Dsl.div
            "neg", unary "neg" Dsl.neg
            "toF32", unary "toF32" Dsl.toF32
            "toI32", unary "toI32" Dsl.toI32
            "toU32", unary "toU32" Dsl.toU32
            "Shader", VFun(fun v -> match v with VString s -> VShader(Shader(s)) | _ -> failwith "Shader expects a name")
        ]
    Map.ofList entries

let private parseNumber (raw : string) : Value =
    let s = raw.Trim()
    if s.EndsWith("u") || s.EndsWith("U") then
        VUInt(uint32 (parseInt (s.Substring(0, s.Length - 1))))
    elif s.EndsWith("f") || s.EndsWith("F") then
        VFloat(parseFloat (s.Substring(0, s.Length - 1)))
    elif s.Contains(".") || s.Contains("e") || s.Contains("E") then
        VFloat(parseFloat s)
    else
        VInt(parseInt s)

let private binaryE (op : string) (a : Value) (b : Value) : Value =
    match a, b with
    | VE x, VE y ->
        match op with
        | "+" -> VE(x + y)
        | "-" -> VE(x - y)
        | "*" -> VE(x * y)
        | "/" -> VE(x / y)
        | "=" -> VE(Dsl.eq x y)
        | "<>" -> VE(Dsl.neq x y)
        | "<" -> VE(Dsl.lt x y)
        | "<=" -> VE(Dsl.le x y)
        | ">" -> VE(Dsl.gt x y)
        | ">=" -> VE(Dsl.ge x y)
        | "&&" -> VE(Dsl.andL x y)
        | "||" -> VE(Dsl.orL x y)
        | _ -> failwithf "unsupported operator %s" op
    | _ ->
        match numberValue a, numberValue b with
        | Some x, Some y ->
            match op with
            | "+" -> VFloat(x + y)
            | "-" -> VFloat(x - y)
            | "*" -> VFloat(x * y)
            | "/" -> VFloat(x / y)
            | "=" -> VBool(x = y)
            | "<>" -> VBool(x <> y)
            | "<" -> VBool(x < y)
            | "<=" -> VBool(x <= y)
            | ">" -> VBool(x > y)
            | ">=" -> VBool(x >= y)
            | _ -> failwithf "unsupported operator %s on numbers" op
        | _ ->
            match a, b, op with
            | VBool x, VBool y, "&&" -> VBool(x && y)
            | VBool x, VBool y, "||" -> VBool(x || y)
            | VBool x, VBool y, "=" -> VBool(x = y)
            | VBool x, VBool y, "<>" -> VBool(x <> y)
            | VString x, VString y, "=" -> VBool(x = y)
            | VString x, VString y, "<>" -> VBool(x <> y)
            | _ -> failwithf "incompatible operands for %s" op

let rec private evalExpr (env : Map<string, Value>) (expr : Expr) : Value =
    match expr with
    | ENum raw -> parseNumber raw
    | EStr s -> VString s
    | EUnit -> VUnit
    | ETuple items -> VTuple(items |> List.map (evalExpr env))
    | EIdent path ->
        match path with
        | [ name ] ->
            match Map.tryFind name env with
            | Some v -> v
            | None ->
                match Map.tryFind name builtins with
                | Some v -> v
                | None -> failwithf "unknown identifier %s" name
        | [ "CType"; name ] ->
            match name with
            | "f32" -> VCType(CType.f32)
            | "i32" -> VCType(CType.i32)
            | "u32" -> VCType(CType.u32)
            | "vec2" -> VCType(CType.vec2)
            | "vec3" -> VCType(CType.vec3)
            | "vec4" -> VCType(CType.vec4)
            | "mat44" -> VCType(CType.mat44)
            | "bool" -> VCType(CType.CBool)
            | "void" -> VCType(CType.CVoid)
            | _ -> failwithf "unknown CType.%s" name
        | [ objName; memberName ] ->
            match Map.tryFind objName env with
            | Some (VShader sh) -> memberFunction sh memberName
            | _ -> failwithf "unknown qualified identifier %s.%s" objName memberName
        | _ -> failwithf "unsupported qualified identifier %s" (String.concat "." path)
    | EApp (f, arg) ->
        let fn = evalExpr env f
        let a = evalExpr env arg
        apply fn a
    | EBin (op, l, r) -> binaryE op (evalExpr env l) (evalExpr env r)
    | EUnary ("-", e) ->
        match evalExpr env e with
        | VE x -> VE(-x)
        | VFloat x -> VFloat(-x)
        | VInt x -> VInt(-x)
        | _ -> failwith "unary minus expects a number or an expression"
    | EUnary ("!", e) ->
        match evalExpr env e with
        | VBool x -> VBool(not x)
        | VE x -> VE(Dsl.notL x)
        | _ -> failwith "unary ! expects a boolean or an expression"
    | EUnary (op, _) -> failwithf "unsupported unary operator %s" op

// ---------------------------------------------------------------------------
// Statement / block evaluator
// ---------------------------------------------------------------------------

let private splitLet (tokens : Token list) : string * Expr =
    let p = Parser(tokens)
    match p.Next().Kind with
    | TIdent "let" -> ()
    | _ -> failwith "expected let"
    let name =
        match p.Next().Kind with
        | TIdent n -> n
        | _ -> failwith "expected a name after let"
    // Optional type annotation: skip to '='.
    if (match p.Peek.Kind with TSym ":" -> true | _ -> false) then
        p.Skip()
        while (match p.Peek.Kind with TSym "=" | TSym "<eof>" -> false | _ -> true) do p.Skip()
    expectSym p "="
    let expr = parseExpr p
    while (match p.Peek.Kind with TSym ")" -> true | _ -> false) do p.Skip()
    if not p.IsEnd then failwith "unexpected trailing tokens in let binding"
    name, expr

let private parseEntryHeader (line : Line) : (string * string) option =
    let tokens = tokenize line.Text
    match tokens with
    | { Kind = TIdent "m" } :: { Kind = TSym "." } :: { Kind = TIdent ("Entry" | "Compute") } :: { Kind = TSym "(" } :: { Kind = TStr name } :: _ ->
        let idx = line.Text.LastIndexOf("->")
        if idx < 0 then None
        else
            let after = line.Text.Substring(idx + 2).Trim()
            let body =
                if after.EndsWith(")") then after.Substring(0, after.Length - 1).Trim()
                else after
            Some(name, body)
    | _ -> None

/// Count parentheses outside strings; return the net balance.
let private parenBalance (text : string) : int =
    let mutable balance = 0
    let mutable inString = false
    let mutable i = 0
    while i < text.Length do
        let c = text.[i]
        if inString then
            if c = '\\' && i + 1 < text.Length then i <- i + 2
            elif c = '"' then inString <- false; i <- i + 1
            else i <- i + 1
        elif c = '"' then
            inString <- true
            i <- i + 1
        elif c = '(' then
            balance <- balance + 1
            i <- i + 1
        elif c = ')' then
            balance <- balance - 1
            i <- i + 1
        else
            i <- i + 1
    balance

/// Remove trailing ')' characters that close an enclosing m.Entry(...) call.
let private trimEntryClose (lines : Line list) : Line list =
    if lines.IsEmpty then lines
    else
        let joined = lines |> List.map (fun l -> l.Text) |> String.concat " "
        let balance = parenBalance joined
        if balance >= 0 then lines
        else
            let need = ref (-balance)
            let mutable reversed = []
            for line in List.rev lines do
                let mutable text = line.Text.TrimEnd()
                while need.Value > 0 && text.EndsWith(")") do
                    text <- text.Substring(0, text.Length - 1).TrimEnd()
                    need.Value <- need.Value - 1
                reversed <- { line with Text = text } :: reversed
            reversed

let rec private evalBlock (lines : Line list) (startEnv : Map<string, Value>) : Value * Map<string, Value> =
    let mutable env = startEnv
    let mutable lastValue = VUnit
    let mutable remaining = lines
    let evalLine (line : Line) (f : unit -> 'a) : 'a =
        try f ()
        with
        | ShaderError (msg, l) -> raise (ShaderError(msg, if l > 0 then l else line.Number))
        | ex -> raise (ShaderError(ex.Message, line.Number))
    while not remaining.IsEmpty do
        let first = remaining.Head
        let rest = remaining.Tail
        if first.Text = ")" || first.Text = "))" then
            remaining <- rest
        else
            // Lines indented deeper than the statement belong to it.
            let mutable cont = []
            let mutable tail = rest
            while not tail.IsEmpty && tail.Head.Indent > first.Indent do
                cont <- cont @ [ tail.Head ]
                tail <- tail.Tail
            remaining <- tail
            match parseEntryHeader first with
            | Some (entryName, inlineBody) ->
                let bodyLines =
                    if inlineBody = "" then cont
                    else
                        let indent = if cont.IsEmpty then first.Indent + 4 else cont.Head.Indent
                        { Indent = indent; Text = inlineBody; Number = first.Number } :: cont
                let bodyLines = trimEntryClose bodyLines
                let shader =
                    match Map.tryFind "m" env with
                    | Some (VShader sh) -> sh
                    | _ -> failAt first.Number "m.Entry: m is not a shader"
                evalLine first (fun () ->
                    shader.Entry(entryName, fun () ->
                        let _, _ = evalBlock bodyLines env
                        ()))
            | None ->
                let stmtLines = first :: cont
                let stmtText = stmtLines |> List.map (fun l -> l.Text) |> String.concat " "
                let tokens = tokenize stmtText
                match tokens with
                | { Kind = TIdent "let" } :: _ ->
                    evalLine first (fun () ->
                        let name, expr = splitLet tokens
                        let value = evalExpr env expr
                        env <- Map.add name value env)
                | _ ->
                    let expr = parseWholeExpr tokens first.Number
                    let value = evalLine first (fun () -> evalExpr env expr)
                    lastValue <- value
    lastValue, env

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

type CompileResult =
    {
        ok : bool
        code : string
        host : obj
        error : string
        line : int
    }

let private hostInfo (sh : Wgsl.Backend.WGSLShader) : obj =
    match sh.iface.uniformBuffers with
    | [] ->
        {| size = 0; fields = [||] |} :> obj
    | b :: _ ->
        let fields =
            b.fields
            |> List.map (fun fld ->
                let kind =
                    if fld.ctype = CType.f32 then 0
                    elif fld.ctype = CType.vec2 then 1
                    else -1
                {| name = fld.name; offset = fld.offset; kind = kind |})
            |> Array.ofList
        {| size = b.size; fields = fields |} :> obj

/// Parse and evaluate the shader source in the browser. Returns the assembled
/// WGSL and the uniform layout, or an error with the offending line.
let compile (source : string) : CompileResult =
    try
        let lines = prepareLines source
        let shaderIdx =
            lines |> List.tryFindIndex (fun l -> l.Text.StartsWith("let shader") && l.Text.Contains("="))
        match shaderIdx with
        | None -> { ok = false; code = ""; host = null; error = "missing `let shader ()`"; line = 0 }
        | Some idx ->
            let header = lines.[idx]
            let bodyLines =
                lines
                |> List.skip (idx + 1)
                |> List.takeWhile (fun l -> l.Indent > header.Indent)
            let bodyLines =
                // Support `let shader () = m.Build()` on one line too.
                let eqIdx = header.Text.IndexOf('=')
                let after = if eqIdx >= 0 then header.Text.Substring(eqIdx + 1).Trim() else ""
                if after = "" then bodyLines
                else { Indent = header.Indent + 4; Text = after; Number = header.Number } :: bodyLines
            if bodyLines.IsEmpty then
                { ok = false; code = ""; host = null; error = "shader () has no body"; line = header.Number }
            else
                let last, _ = evalBlock bodyLines Map.empty
                match last with
                | VModule module' ->
                    let entries =
                        module'.values
                        |> List.choose (function CEntryDef e -> Some e | _ -> None)
                    if not (entries |> List.exists (fun e -> e.cEntryName = "vs_main")) then
                        { ok = false; code = ""; host = null; error = "missing vs_main entry"; line = 0 }
                    elif not (entries |> List.exists (fun e -> e.cEntryName = "fs_main")) then
                        { ok = false; code = ""; host = null; error = "missing fs_main entry"; line = 0 }
                    else
                        let fs = entries |> List.find (fun e -> e.cEntryName = "fs_main")
                        if not (fs.cOutputs |> List.exists (fun o -> o.cParamSemantic = "out_color")) then
                            { ok = false; code = ""; host = null; error = "fs_main must write out_color"; line = 0 }
                        else
                            let sh = Wgsl.Backend.Assemble.assemble Wgsl.Backend.Config.defaultConfig module'
                            { ok = true; code = sh.code; host = hostInfo sh; error = ""; line = 0 }
                | _ ->
                    { ok = false; code = ""; host = null; error = "shader () must end with m.Build()"; line = 0 }
    with
    | ShaderError (msg, line) -> { ok = false; code = ""; host = null; error = msg; line = line }
    | ex -> { ok = false; code = ""; host = null; error = ex.Message; line = 0 }
