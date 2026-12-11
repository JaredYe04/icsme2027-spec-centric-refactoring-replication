// Go AST rule and complexity extractor using Go stdlib go/parser and go/ast.
//
// Reads Go source code from stdin and outputs JSON:
//
//	{"entry": ..., "decisions": ..., "complexity": ..., "maxNestingDepth": ..., "rules": [{"when", "action", "line"}]}
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"go/ast"
	"go/parser"
	"go/printer"
	"go/token"
	"io"
	"os"
	"strings"
)

type Rule struct {
	When   string `json:"when"`
	Action string `json:"action"`
	Line   int    `json:"line"`
}

type Output struct {
	Entry           string `json:"entry"`
	Decisions       int    `json:"decisions"`
	Complexity      int    `json:"complexity"`
	MaxNestingDepth int    `json:"maxNestingDepth"`
	Rules           []Rule `json:"rules"`
}

type funcMatch struct {
	qualified string
	short     string
	decl      *ast.FuncDecl
}

type analyzer struct {
	fset            *token.FileSet
	lineOffset      int
	decisions       int
	boolBranches    int
	maxNestingDepth int
	rules           []Rule
}

func (a *analyzer) lineOf(pos token.Pos) int {
	if !pos.IsValid() {
		return 1
	}
	line := a.fset.Position(pos).Line - a.lineOffset
	if line < 1 {
		return 1
	}
	return line
}

func (a *analyzer) formatNode(node any) string {
	if node == nil {
		return ""
	}
	var buf bytes.Buffer
	if err := printer.Fprint(&buf, a.fset, node); err != nil {
		return ""
	}
	return strings.Join(strings.Fields(buf.String()), " ")
}

func (a *analyzer) enterDepth(depth int) {
	if depth > a.maxNestingDepth {
		a.maxNestingDepth = depth
	}
}

func isOuterParenthesized(expr string) bool {
	s := strings.TrimSpace(expr)
	if len(s) < 2 || s[0] != '(' || s[len(s)-1] != ')' {
		return false
	}
	depth := 0
	var quote byte
	escaped := false
	for i := 0; i < len(s); i++ {
		ch := s[i]
		if escaped {
			escaped = false
			continue
		}
		if quote != 0 {
			if quote != '`' && ch == '\\' {
				escaped = true
			} else if ch == quote {
				quote = 0
			}
			continue
		}
		if ch == '"' || ch == '\'' || ch == '`' {
			quote = ch
		} else if ch == '(' {
			depth++
		} else if ch == ')' {
			depth--
			if depth == 0 && i < len(s)-1 {
				return false
			}
		}
	}
	return depth == 0
}

func hasTopLevelDisjunction(expr string) bool {
	depth := 0
	var quote byte
	escaped := false
	for i := 0; i < len(expr); i++ {
		ch := expr[i]
		if escaped {
			escaped = false
			continue
		}
		if quote != 0 {
			if quote != '`' && ch == '\\' {
				escaped = true
			} else if ch == quote {
				quote = 0
			}
			continue
		}
		if ch == '"' || ch == '\'' || ch == '`' {
			quote = ch
		} else if ch == '(' || ch == '[' || ch == '{' {
			depth++
		} else if ch == ')' || ch == ']' || ch == '}' {
			if depth > 0 {
				depth--
			}
		} else if depth == 0 && ch == '|' && i+1 < len(expr) && expr[i+1] == '|' {
			return true
		}
	}
	return false
}

func wrapDisjunction(cond string) string {
	s := strings.TrimSpace(cond)
	if hasTopLevelDisjunction(s) && !isOuterParenthesized(s) {
		return "(" + s + ")"
	}
	return s
}

func joinGuards(guards []string) string {
	if len(guards) == 0 {
		return "default"
	}
	if len(guards) == 1 {
		return guards[0]
	}
	wrapped := make([]string, len(guards))
	for i, g := range guards {
		wrapped[i] = wrapDisjunction(g)
	}
	return strings.Join(wrapped, " && ")
}

func withGuard(guards []string, extra string) []string {
	next := make([]string, len(guards)+1)
	copy(next, guards)
	next[len(guards)] = extra
	return next
}

func (a *analyzer) emit(guards []string, action string, pos token.Pos) {
	a.rules = append(a.rules, Rule{
		When:   joinGuards(guards),
		Action: action,
		Line:   a.lineOf(pos),
	})
}

func countBoolOps(expr ast.Expr) int {
	if expr == nil {
		return 0
	}
	count := 0
	ast.Inspect(expr, func(n ast.Node) bool {
		if bin, ok := n.(*ast.BinaryExpr); ok {
			if bin.Op == token.LAND || bin.Op == token.LOR {
				count++
			}
		}
		return true
	})
	return count
}

func receiverTypeName(expr ast.Expr) string {
	switch t := expr.(type) {
	case *ast.StarExpr:
		return receiverTypeName(t.X)
	case *ast.Ident:
		return t.Name
	case *ast.IndexExpr:
		return receiverTypeName(t.X)
	case *ast.IndexListExpr:
		return receiverTypeName(t.X)
	default:
		return ""
	}
}

func findTargetFunc(file *ast.File, entryName string) (funcMatch, error) {
	var funcs []funcMatch
	for _, decl := range file.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Body == nil {
			continue
		}
		short := fn.Name.Name
		qualified := short
		if fn.Recv != nil && len(fn.Recv.List) > 0 {
			if recvName := receiverTypeName(fn.Recv.List[0].Type); recvName != "" {
				qualified = recvName + "." + short
			}
		}
		funcs = append(funcs, funcMatch{
			qualified: qualified,
			short:     short,
			decl:      fn,
		})
	}
	if len(funcs) == 0 {
		return funcMatch{}, fmt.Errorf("no function or method found in Go source")
	}
	if entryName == "" {
		return funcs[0], nil
	}
	for _, f := range funcs {
		if f.qualified == entryName || f.short == entryName {
			return f, nil
		}
	}
	return funcMatch{}, fmt.Errorf("entry %q not found in Go source", entryName)
}

func (a *analyzer) walkBranch(stmts []ast.Stmt, guards []string, depth int) {
	before := len(a.rules)
	a.walkStmts(stmts, guards, depth)
	if len(a.rules) == before && len(stmts) > 0 {
		first := stmts[0]
		a.emit(guards, a.formatNode(first), first.Pos())
	}
}

func (a *analyzer) walkStmts(stmts []ast.Stmt, guards []string, depth int) {
	for _, stmt := range stmts {
		a.walkStmt(stmt, guards, depth)
	}
}

func (a *analyzer) walkStmt(stmt ast.Stmt, guards []string, depth int) {
	switch s := stmt.(type) {
	case *ast.BlockStmt:
		a.walkStmts(s.List, guards, depth)
	case *ast.IfStmt:
		a.walkIf(s, guards, depth, false)
	case *ast.SwitchStmt:
		a.walkSwitch(s, guards, depth)
	case *ast.TypeSwitchStmt:
		a.walkTypeSwitch(s, guards, depth)
	case *ast.SelectStmt:
		a.walkSelect(s, guards, depth)
	case *ast.ForStmt:
		a.decisions++
		a.boolBranches += countBoolOps(s.Cond)
		nextDepth := depth + 1
		a.enterDepth(nextDepth)
		label := "for"
		if s.Cond != nil {
			label = "for " + a.formatNode(s.Cond)
		}
		a.walkBranch(s.Body.List, withGuard(guards, label), nextDepth)
	case *ast.RangeStmt:
		a.decisions++
		nextDepth := depth + 1
		a.enterDepth(nextDepth)
		label := "for range " + a.formatNode(s.X)
		a.walkBranch(s.Body.List, withGuard(guards, label), nextDepth)
	case *ast.ReturnStmt:
		a.emit(guards, a.formatNode(s), s.Pos())
	case *ast.ExprStmt:
		if call, ok := s.X.(*ast.CallExpr); ok {
			if ident, ok := call.Fun.(*ast.Ident); ok && ident.Name == "panic" {
				a.emit(guards, a.formatNode(s), s.Pos())
			}
		}
	case *ast.DeferStmt:
		if s.Call != nil {
			a.emit(withGuard(guards, "defer"), a.formatNode(s), s.Pos())
		}
	}
}

func (a *analyzer) walkIf(s *ast.IfStmt, guards []string, depth int, isElseIf bool) {
	a.decisions++
	a.boolBranches += countBoolOps(s.Cond)
	nextDepth := depth + 1
	if isElseIf {
		nextDepth = depth
	}
	a.enterDepth(nextDepth)

	cond := a.formatNode(s.Cond)
	if s.Init != nil {
		cond = a.formatNode(s.Init) + "; " + cond
	}
	a.walkBranch(s.Body.List, withGuard(guards, cond), nextDepth)

	if s.Else != nil {
		negGuards := withGuard(guards, "!("+cond+")")
		switch e := s.Else.(type) {
		case *ast.IfStmt:
			a.walkIf(e, negGuards, nextDepth, true)
		case *ast.BlockStmt:
			a.walkBranch(e.List, negGuards, nextDepth)
		default:
			a.walkBranch([]ast.Stmt{e}, negGuards, nextDepth)
		}
	}
}

func (a *analyzer) walkSwitch(s *ast.SwitchStmt, guards []string, depth int) {
	nextDepth := depth + 1
	a.enterDepth(nextDepth)
	tag := ""
	if s.Tag != nil {
		tag = a.formatNode(s.Tag)
	}
	for _, stmt := range s.Body.List {
		cc, ok := stmt.(*ast.CaseClause)
		if !ok {
			continue
		}
		var caseGuard string
		if len(cc.List) == 0 {
			if tag != "" {
				caseGuard = "switch(" + tag + ") default"
			} else {
				caseGuard = "switch default"
			}
		} else {
			a.decisions++
			parts := make([]string, 0, len(cc.List))
			for _, expr := range cc.List {
				a.boolBranches += countBoolOps(expr)
				exprStr := a.formatNode(expr)
				if tag != "" {
					parts = append(parts, tag+" == "+exprStr)
				} else {
					parts = append(parts, exprStr)
				}
			}
			caseGuard = strings.Join(parts, " || ")
		}
		a.walkBranch(cc.Body, withGuard(guards, caseGuard), nextDepth)
	}
}

func (a *analyzer) walkTypeSwitch(s *ast.TypeSwitchStmt, guards []string, depth int) {
	nextDepth := depth + 1
	a.enterDepth(nextDepth)
	assign := a.formatNode(s.Assign)
	for _, stmt := range s.Body.List {
		cc, ok := stmt.(*ast.CaseClause)
		if !ok {
			continue
		}
		var caseGuard string
		if len(cc.List) == 0 {
			caseGuard = "type-switch(" + assign + ") default"
		} else {
			a.decisions++
			parts := make([]string, 0, len(cc.List))
			for _, expr := range cc.List {
				parts = append(parts, assign+" is "+a.formatNode(expr))
			}
			caseGuard = strings.Join(parts, " || ")
		}
		a.walkBranch(cc.Body, withGuard(guards, caseGuard), nextDepth)
	}
}

func (a *analyzer) walkSelect(s *ast.SelectStmt, guards []string, depth int) {
	nextDepth := depth + 1
	a.enterDepth(nextDepth)
	for _, stmt := range s.Body.List {
		cc, ok := stmt.(*ast.CommClause)
		if !ok {
			continue
		}
		var guard string
		if cc.Comm == nil {
			guard = "select default"
		} else {
			a.decisions++
			guard = "select " + a.formatNode(cc.Comm)
		}
		a.walkBranch(cc.Body, withGuard(guards, guard), nextDepth)
	}
}

func parseGoSource(src string) (*token.FileSet, *ast.File, int, error) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "input.go", src, 0)
	if err == nil {
		return fset, file, 0, nil
	}
	trimmed := strings.TrimSpace(src)
	if !strings.HasPrefix(trimmed, "package ") {
		fset2 := token.NewFileSet()
		wrapped := "package main\n" + src
		file2, err2 := parser.ParseFile(fset2, "input.go", wrapped, 0)
		if err2 == nil {
			return fset2, file2, 1, nil
		}
	}
	return nil, nil, 0, err
}

func main() {
	entryFlag := flag.String("entry", "", "Function or Receiver.Method name")
	flag.Parse()

	raw, err := io.ReadAll(os.Stdin)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed reading stdin: %v\n", err)
		os.Exit(1)
	}

	fset, file, lineOffset, err := parseGoSource(string(raw))
	if err != nil {
		fmt.Fprintf(os.Stderr, "parse error: %v\n", err)
		os.Exit(1)
	}

	target, err := findTargetFunc(file, *entryFlag)
	if err != nil {
		fmt.Fprintf(os.Stderr, "%v\n", err)
		os.Exit(1)
	}

	an := &analyzer{
		fset:       fset,
		lineOffset: lineOffset,
		rules:      make([]Rule, 0),
	}
	an.walkStmts(target.decl.Body.List, nil, 0)

	out := Output{
		Entry:           target.qualified,
		Decisions:       an.decisions,
		Complexity:      1 + an.decisions + an.boolBranches,
		MaxNestingDepth: an.maxNestingDepth,
		Rules:           an.rules,
	}
	if err := json.NewEncoder(os.Stdout).Encode(out); err != nil {
		fmt.Fprintf(os.Stderr, "encode error: %v\n", err)
		os.Exit(1)
	}
}
