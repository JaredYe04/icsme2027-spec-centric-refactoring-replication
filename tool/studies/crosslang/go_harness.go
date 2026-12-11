// Go AST inspection, line-coverage instrumentation, and structural check tool
// for Study 3 crosslang benchmark.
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
	"sort"
	"strconv"
	"strings"
)

type InspectFile struct {
	Repo   string `json:"repo"`
	Path   string `json:"path"`
	Source string `json:"source"`
}

type InspectInput struct {
	Files []InspectFile `json:"files"`
}

type ParamInfo struct {
	Name   string `json:"name"`
	Type   string `json:"type"`
	GoType string `json:"goType"`
}

type MetricsInfo struct {
	DecisionCount        int  `json:"decisionCount"`
	CyclomaticComplexity int  `json:"cyclomaticComplexity"`
	MaxNestingDepth      int  `json:"maxNestingDepth"`
	IfNestingDepth       int  `json:"ifNestingDepth"`
	IfCount              int  `json:"ifCount"`
	StmtCount            int  `json:"stmtCount"`
	HasSwitchOrMap       bool `json:"hasSwitchOrMap"`
}

type Candidate struct {
	Repo       string      `json:"repo"`
	Path       string      `json:"path"`
	Language   string      `json:"language"`
	Entry      string      `json:"entry"`
	Source     string      `json:"source"`
	Params     []ParamInfo `json:"params"`
	ReturnType string      `json:"returnType"`
	HasError   bool        `json:"hasError"`
	Metrics    MetricsInfo `json:"metrics"`
	LineCount  int         `json:"lineCount"`
}

type InspectStats struct {
	FilesScanned        int `json:"filesScanned"`
	FunctionsScanned    int `json:"functionsScanned"`
	PassedComplexity    int `json:"passedComplexity"`
	PassedSelfContained int `json:"passedSelfContained"`
}

type InspectOutput struct {
	Stats      InspectStats `json:"stats"`
	Candidates []Candidate  `json:"candidates"`
}

var allowedStdlibImports = map[string]bool{
	"bytes":           true,
	"cmp":             true,
	"encoding/base64": true,
	"encoding/binary": true,
	"encoding/hex":    true,
	"errors":          true,
	"fmt":             true,
	"html":            true,
	"maps":            true,
	"math":            true,
	"math/bits":       true,
	"net/url":         true,
	"path":            true,
	"path/filepath":   true,
	"regexp":          true,
	"slices":          true,
	"sort":            true,
	"strconv":         true,
	"strings":         true,
	"unicode":         true,
	"unicode/utf8":    true,
}

var supportedGoTypes = map[string]string{
	"int":      "int",
	"int32":    "int",
	"int64":    "int",
	"uint":     "int",
	"uint32":   "int",
	"uint64":   "int",
	"float32":  "float",
	"float64":  "float",
	"bool":     "bool",
	"string":   "str",
	"[]int":    "list_int",
	"[]string": "list_str",
	"[]byte":   "str",
	"byte":     "int",
	"rune":     "int",
}

var goPredeclared = map[string]bool{
	"true": true, "false": true, "nil": true, "iota": true,
	"int": true, "int8": true, "int16": true, "int32": true, "int64": true,
	"uint": true, "uint8": true, "uint16": true, "uint32": true, "uint64": true,
	"uintptr": true, "float32": true, "float64": true, "bool": true, "string": true,
	"byte": true, "rune": true, "error": true, "any": true,
	"len": true, "cap": true, "make": true, "new": true, "append": true,
	"copy": true, "delete": true, "min": true, "max": true, "clear": true,
	"panic": true, "recover": true,
}

func formatNode(fset *token.FileSet, n any) string {
	var buf bytes.Buffer
	if err := printer.Fprint(&buf, fset, n); err != nil {
		return ""
	}
	return buf.String()
}

func countBoolOps(expr ast.Expr) int {
	if expr == nil {
		return 0
	}
	cnt := 0
	ast.Inspect(expr, func(n ast.Node) bool {
		if b, ok := n.(*ast.BinaryExpr); ok {
			if b.Op == token.LAND || b.Op == token.LOR {
				cnt++
			}
		}
		return true
	})
	return cnt
}

func computeGoMetrics(fn *ast.FuncDecl) MetricsInfo {
	decisions := 0
	boolBranches := 0
	maxDepth := 0
	ifNestingDepth := 0
	ifCount := 0
	stmtCount := 0
	hasSwitchOrMap := false

	var walkStmts func([]ast.Stmt, int, int)
	var walkStmt func(ast.Stmt, int, int)
	var walkIf func(*ast.IfStmt, int, int, bool)

	enter := func(d int, ifD int) {
		if d > maxDepth {
			maxDepth = d
		}
		if ifD > ifNestingDepth {
			ifNestingDepth = ifD
		}
	}

	if fn.Body != nil {
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			if cl, ok := n.(*ast.CompositeLit); ok {
				if _, isMap := cl.Type.(*ast.MapType); isMap && len(cl.Elts) >= 2 {
					hasSwitchOrMap = true
				}
			}
			return true
		})
	}

	walkIf = func(s *ast.IfStmt, depth int, ifDepth int, isElseIf bool) {
		decisions++
		ifCount++
		boolBranches += countBoolOps(s.Cond)
		nd := depth + 1
		nif := ifDepth + 1
		if isElseIf {
			nd = depth
			nif = ifDepth
		}
		enter(nd, nif)
		walkStmts(s.Body.List, nd, nif)
		if s.Else != nil {
			switch e := s.Else.(type) {
			case *ast.IfStmt:
				walkIf(e, nd, nif, true)
			case *ast.BlockStmt:
				walkStmts(e.List, nd, nif)
			default:
				walkStmt(e, nd, nif)
			}
		}
	}

	walkStmt = func(stmt ast.Stmt, depth int, ifDepth int) {
		if _, isBlk := stmt.(*ast.BlockStmt); !isBlk {
			stmtCount++
		}
		switch s := stmt.(type) {
		case *ast.BlockStmt:
			walkStmts(s.List, depth, ifDepth)
		case *ast.IfStmt:
			walkIf(s, depth, ifDepth, false)
		case *ast.SwitchStmt:
			hasSwitchOrMap = true
			enter(depth+1, ifDepth)
			for _, st := range s.Body.List {
				if cc, ok := st.(*ast.CaseClause); ok {
					if len(cc.List) > 0 {
						decisions++
						for _, ex := range cc.List {
							boolBranches += countBoolOps(ex)
						}
					}
					walkStmts(cc.Body, depth+1, ifDepth)
				}
			}
		case *ast.TypeSwitchStmt:
			hasSwitchOrMap = true
			enter(depth+1, ifDepth)
			for _, st := range s.Body.List {
				if cc, ok := st.(*ast.CaseClause); ok {
					if len(cc.List) > 0 {
						decisions++
					}
					walkStmts(cc.Body, depth+1, ifDepth)
				}
			}
		case *ast.ForStmt:
			decisions++
			boolBranches += countBoolOps(s.Cond)
			enter(depth+1, ifDepth)
			walkStmts(s.Body.List, depth+1, ifDepth)
		case *ast.RangeStmt:
			decisions++
			enter(depth+1, ifDepth)
			walkStmts(s.Body.List, depth+1, ifDepth)
		}
	}

	walkStmts = func(list []ast.Stmt, depth int, ifDepth int) {
		for _, st := range list {
			walkStmt(st, depth, ifDepth)
		}
	}

	if fn.Body != nil {
		walkStmts(fn.Body.List, 0, 0)
	}
	return MetricsInfo{
		DecisionCount:        decisions,
		CyclomaticComplexity: 1 + decisions + boolBranches,
		MaxNestingDepth:      maxDepth,
		IfNestingDepth:       ifNestingDepth,
		IfCount:              ifCount,
		StmtCount:            stmtCount,
		HasSwitchOrMap:       hasSwitchOrMap,
	}
}

func extractParams(fset *token.FileSet, fn *ast.FuncDecl) ([]ParamInfo, bool) {
	if fn.Type.Params == nil {
		return nil, false
	}
	var out []ParamInfo
	for _, field := range fn.Type.Params.List {
		goType := formatNode(fset, field.Type)
		normType, ok := supportedGoTypes[goType]
		if !ok {
			return nil, false
		}
		if len(field.Names) == 0 {
			return nil, false
		}
		for _, name := range field.Names {
			out = append(out, ParamInfo{
				Name:   name.Name,
				Type:   normType,
				GoType: goType,
			})
		}
	}
	if len(out) < 1 || len(out) > 4 {
		return nil, false
	}
	return out, true
}

func extractReturn(fset *token.FileSet, fn *ast.FuncDecl) (string, bool, bool) {
	if fn.Type.Results == nil || len(fn.Type.Results.List) == 0 {
		return "", false, false
	}
	var types []string
	for _, r := range fn.Type.Results.List {
		t := formatNode(fset, r.Type)
		n := len(r.Names)
		if n == 0 {
			n = 1
		}
		for i := 0; i < n; i++ {
			types = append(types, t)
		}
	}
	if len(types) == 1 {
		if _, ok := supportedGoTypes[types[0]]; ok {
			return types[0], false, true
		}
		return "", false, false
	}
	if len(types) == 2 && types[1] == "error" {
		if _, ok := supportedGoTypes[types[0]]; ok {
			return types[0], true, true
		}
	}
	return "", false, false
}

func collectTopConsts(fset *token.FileSet, file *ast.File) map[string]string {
	consts := map[string]string{}
	for _, decl := range file.Decls {
		gd, ok := decl.(*ast.GenDecl)
		if !ok || (gd.Tok != token.CONST && gd.Tok != token.VAR) {
			continue
		}
		for _, spec := range gd.Specs {
			vs, ok := spec.(*ast.ValueSpec)
			if !ok || len(vs.Names) != 1 || len(vs.Values) != 1 {
				continue
			}
			val := vs.Values[0]
			name := vs.Names[0].Name
			if gd.Tok == token.CONST {
				switch val.(type) {
				case *ast.BasicLit, *ast.BinaryExpr, *ast.UnaryExpr:
					txt := fmt.Sprintf("const %s = %s", name, formatNode(fset, val))
					if len(txt) <= 180 && !strings.Contains(txt, "iota") {
						consts[name] = txt
					}
				}
			} else if ce, ok := val.(*ast.CallExpr); ok {
				if sel, ok := ce.Fun.(*ast.SelectorExpr); ok {
					if id, ok := sel.X.(*ast.Ident); ok && id.Name == "errors" && sel.Sel.Name == "New" {
						txt := fmt.Sprintf("var %s = %s", name, formatNode(fset, val))
						if len(txt) <= 180 {
							consts[name] = txt
						}
					}
				}
			} else if cl, ok := val.(*ast.CompositeLit); ok {
				if _, isArr := cl.Type.(*ast.ArrayType); isArr {
					txt := fmt.Sprintf("var %s = %s", name, formatNode(fset, val))
					if len(txt) <= 600 {
						consts[name] = txt
					}
				} else if _, isMap := cl.Type.(*ast.MapType); isMap {
					txt := fmt.Sprintf("var %s = %s", name, formatNode(fset, val))
					if len(txt) <= 600 {
						consts[name] = txt
					}
				}
			}
		}
	}
	return consts
}

func collectImports(file *ast.File) (map[string]string, bool) {
	aliasToPath := map[string]string{}
	for _, imp := range file.Imports {
		p, err := strconv.Unquote(imp.Path.Value)
		if err != nil {
			return nil, false
		}
		alias := ""
		if imp.Name != nil {
			if imp.Name.Name == "." || imp.Name.Name == "_" {
				return nil, false
			}
			alias = imp.Name.Name
		} else {
			parts := strings.Split(p, "/")
			alias = parts[len(parts)-1]
		}
		aliasToPath[alias] = p
	}
	return aliasToPath, true
}

func analyzeBodyRefs(
	fn *ast.FuncDecl,
	params []ParamInfo,
	imports map[string]string,
	consts map[string]string,
	fileFuncs map[string]*ast.FuncDecl,
) ([]string, []string, []string, bool) {
	bound := map[string]bool{fn.Name.Name: true}
	for _, p := range params {
		bound[p.Name] = true
	}
	if fn.Type.Results != nil {
		for _, r := range fn.Type.Results.List {
			for _, n := range r.Names {
				bound[n.Name] = true
			}
		}
	}
	// Collect local variable bindings inside function body
	ast.Inspect(fn.Body, func(n ast.Node) bool {
		switch s := n.(type) {
		case *ast.AssignStmt:
			if s.Tok == token.DEFINE {
				for _, lhs := range s.Lhs {
					if id, ok := lhs.(*ast.Ident); ok {
						bound[id.Name] = true
					}
				}
			}
		case *ast.ValueSpec:
			for _, id := range s.Names {
				bound[id.Name] = true
			}
		case *ast.RangeStmt:
			if s.Tok == token.DEFINE {
				if id, ok := s.Key.(*ast.Ident); ok {
					bound[id.Name] = true
				}
				if id, ok := s.Value.(*ast.Ident); ok {
					bound[id.Name] = true
				}
			}
		}
		return true
	})

	usedImports := map[string]bool{}
	usedConsts := map[string]bool{}
	usedHelpers := map[string]bool{}
	var checkExpr func(ast.Node, bool) bool
	checkExpr = func(node ast.Node, isSel bool) bool {
		if node == nil {
			return true
		}
		switch x := node.(type) {
		case *ast.GoStmt, *ast.SelectStmt, *ast.ChanType:
			return false
		case *ast.SelectorExpr:
			if id, isId := x.X.(*ast.Ident); isId && !bound[id.Name] {
				pkgPath, isImp := imports[id.Name]
				if !isImp || !allowedStdlibImports[pkgPath] {
					return false
				}
				usedImports[id.Name] = true
				return true
			}
			return checkExpr(x.X, false)
		case *ast.KeyValueExpr:
			return checkExpr(x.Value, false)
		case *ast.Field:
			return true
		case *ast.Ident:
			if isSel {
				return true
			}
			name := x.Name
			if name == "_" || bound[name] || goPredeclared[name] {
				return true
			}
			if _, isConst := consts[name]; isConst {
				usedConsts[name] = true
				return true
			}
			if _, isHelper := fileFuncs[name]; isHelper {
				usedHelpers[name] = true
				return true
			}
			return false
		case *ast.BlockStmt:
			for _, st := range x.List {
				if !checkExpr(st, false) {
					return false
				}
			}
			return true
		case *ast.IfStmt:
			if !checkExpr(x.Init, false) || !checkExpr(x.Cond, false) || !checkExpr(x.Body, false) || !checkExpr(x.Else, false) {
				return false
			}
			return true
		case *ast.ForStmt:
			return checkExpr(x.Init, false) && checkExpr(x.Cond, false) && checkExpr(x.Post, false) && checkExpr(x.Body, false)
		case *ast.RangeStmt:
			return checkExpr(x.X, false) && checkExpr(x.Body, false)
		case *ast.SwitchStmt:
			return checkExpr(x.Init, false) && checkExpr(x.Tag, false) && checkExpr(x.Body, false)
		case *ast.CaseClause:
			for _, e := range x.List {
				if !checkExpr(e, false) {
					return false
				}
			}
			for _, st := range x.Body {
				if !checkExpr(st, false) {
					return false
				}
			}
			return true
		case *ast.AssignStmt:
			for _, l := range x.Lhs {
				if !checkExpr(l, false) {
					return false
				}
			}
			for _, r := range x.Rhs {
				if !checkExpr(r, false) {
					return false
				}
			}
			return true
		case *ast.ReturnStmt:
			for _, r := range x.Results {
				if !checkExpr(r, false) {
					return false
				}
			}
			return true
		case *ast.ExprStmt:
			return checkExpr(x.X, false)
		case *ast.IncDecStmt:
			return checkExpr(x.X, false)
		case *ast.DeclStmt:
			return checkExpr(x.Decl, false)
		case *ast.GenDecl:
			for _, sp := range x.Specs {
				if !checkExpr(sp, false) {
					return false
				}
			}
			return true
		case *ast.ValueSpec:
			if !checkExpr(x.Type, false) {
				return false
			}
			for _, v := range x.Values {
				if !checkExpr(v, false) {
					return false
				}
			}
			return true
		case *ast.BranchStmt, *ast.EmptyStmt:
			return true
		case *ast.CallExpr:
			if !checkExpr(x.Fun, false) {
				return false
			}
			for _, a := range x.Args {
				if !checkExpr(a, false) {
					return false
				}
			}
			return true
		case *ast.BinaryExpr:
			return checkExpr(x.X, false) && checkExpr(x.Y, false)
		case *ast.UnaryExpr:
			return checkExpr(x.X, false)
		case *ast.ParenExpr:
			return checkExpr(x.X, false)
		case *ast.IndexExpr:
			return checkExpr(x.X, false) && checkExpr(x.Index, false)
		case *ast.SliceExpr:
			return checkExpr(x.X, false) && checkExpr(x.Low, false) && checkExpr(x.High, false) && checkExpr(x.Max, false)
		case *ast.CompositeLit:
			if !checkExpr(x.Type, false) {
				return false
			}
			for _, e := range x.Elts {
				if !checkExpr(e, false) {
					return false
				}
			}
			return true
		case *ast.ArrayType:
			return checkExpr(x.Elt, false)
		case *ast.MapType:
			return checkExpr(x.Key, false) && checkExpr(x.Value, false)
		case *ast.TypeAssertExpr:
			return checkExpr(x.X, false) && checkExpr(x.Type, false)
		case *ast.Ellipsis:
			return checkExpr(x.Elt, false)
		case *ast.StarExpr:
			return checkExpr(x.X, false)
		case *ast.TypeSwitchStmt:
			return checkExpr(x.Assign, false) && checkExpr(x.Body, false)
		case *ast.BasicLit, *ast.InterfaceType:
			return true
		default:
			return false
		}
	}

	if !checkExpr(fn.Body, false) || len(usedHelpers) > 2 {
		return nil, nil, nil, false
	}

	var impList, constList, helperList []string
	for k := range usedImports {
		impList = append(impList, k)
	}
	for k := range usedConsts {
		constList = append(constList, k)
	}
	for k := range usedHelpers {
		helperList = append(helperList, k)
	}
	sort.Strings(impList)
	sort.Strings(constList)
	sort.Strings(helperList)
	return impList, constList, helperList, true
}

func handleInspect(raw []byte) {
	var in InspectInput
	if err := json.Unmarshal(raw, &in); err != nil {
		fmt.Fprintf(os.Stderr, "json error: %v\n", err)
		os.Exit(1)
	}
	var out InspectOutput
	out.Candidates = []Candidate{}

	for _, file := range in.Files {
		out.Stats.FilesScanned++
		fset := token.NewFileSet()
		astFile, err := parser.ParseFile(fset, file.Path, file.Source, 0)
		if err != nil {
			continue
		}
		imports, impOk := collectImports(astFile)
		if !impOk {
			continue
		}
		consts := collectTopConsts(fset, astFile)

		fileFuncs := map[string]*ast.FuncDecl{}
		for _, decl := range astFile.Decls {
			if fn, ok := decl.(*ast.FuncDecl); ok && fn.Body != nil && fn.Recv == nil {
				if fn.Type.TypeParams == nil || len(fn.Type.TypeParams.List) == 0 {
					fileFuncs[fn.Name.Name] = fn
				}
			}
		}

		for _, decl := range astFile.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil || fn.Recv != nil {
				continue
			}
			out.Stats.FunctionsScanned++
			if fn.Type.TypeParams != nil && len(fn.Type.TypeParams.List) > 0 {
				continue
			}
			startLn := fset.Position(fn.Pos()).Line
			endLn := fset.Position(fn.End()).Line
			lineCount := endLn - startLn + 1
			if lineCount < 8 || lineCount > 140 {
				continue
			}
			metrics := computeGoMetrics(fn)
			if metrics.DecisionCount < 5 && !(metrics.CyclomaticComplexity >= 6 && metrics.DecisionCount >= 4) {
				continue
			}
			out.Stats.PassedComplexity++

			params, pOk := extractParams(fset, fn)
			retType, hasErr, rOk := extractReturn(fset, fn)
			if !pOk || !rOk {
				continue
			}
			usedImps, usedConsts, usedHelpers, bodyOk := analyzeBodyRefs(fn, params, imports, consts, fileFuncs)
			if !bodyOk {
				continue
			}

			// Verify every referenced sibling helper is itself self-contained (no further helpers)
			allImpSet := map[string]bool{}
			for _, im := range usedImps {
				allImpSet[im] = true
			}
			allConstSet := map[string]bool{}
			for _, cn := range usedConsts {
				allConstSet[cn] = true
			}
			helpersOk := true
			for _, hname := range usedHelpers {
				hfn := fileFuncs[hname]
				if hfn == nil {
					helpersOk = false
					break
				}
				hImps, hConsts, hSubHelpers, hOk := analyzeBodyRefs(hfn, nil, imports, consts, map[string]*ast.FuncDecl{})
				if !hOk || len(hSubHelpers) > 0 || len(formatNode(fset, hfn)) > 1600 {
					helpersOk = false
					break
				}
				for _, im := range hImps {
					allImpSet[im] = true
				}
				for _, cn := range hConsts {
					allConstSet[cn] = true
				}
			}
			if !helpersOk {
				continue
			}

			var impSorted, constSorted []string
			for k := range allConstSet {
				if strings.Contains(consts[k], "errors.New") {
					allImpSet["errors"] = true
				}
				constSorted = append(constSorted, k)
			}
			for k := range allImpSet {
				impSorted = append(impSorted, k)
			}
			sort.Strings(impSorted)
			sort.Strings(constSorted)

			var sb strings.Builder
			sb.WriteString("package target\n\n")
			if len(impSorted) > 0 {
				sb.WriteString("import (\n")
				for _, alias := range impSorted {
					p := imports[alias]
					if p == "" {
						p = alias
					}
					parts := strings.Split(p, "/")
					if parts[len(parts)-1] == alias {
						sb.WriteString(fmt.Sprintf("\t%q\n", p))
					} else {
						sb.WriteString(fmt.Sprintf("\t%s %q\n", alias, p))
					}
				}
				sb.WriteString(")\n\n")
			}
			for _, cname := range constSorted {
				cdecl := consts[cname]
				sb.WriteString(cdecl)
				sb.WriteString("\n")
			}
			if len(constSorted) > 0 {
				sb.WriteString("\n")
			}
			sb.WriteString(formatNode(fset, fn))
			sb.WriteString("\n")
			for _, hname := range usedHelpers {
				sb.WriteString("\n")
				sb.WriteString(formatNode(fset, fileFuncs[hname]))
				sb.WriteString("\n")
			}
			snippet := sb.String()
			if len(snippet) > 5000 {
				continue
			}
			out.Stats.PassedSelfContained++
			out.Candidates = append(out.Candidates, Candidate{
				Repo:       file.Repo,
				Path:       file.Path,
				Language:   "go",
				Entry:      fn.Name.Name,
				Source:     snippet,
				Params:     params,
				ReturnType: retType,
				HasError:   hasErr,
				Metrics:    metrics,
				LineCount:  lineCount,
			})
		}
	}
	_ = json.NewEncoder(os.Stdout).Encode(out)
}

func makeCovCall(fnName string, line int) *ast.ExprStmt {
	return &ast.ExprStmt{
		X: &ast.CallExpr{
			Fun:  ast.NewIdent(fnName),
			Args: []ast.Expr{&ast.BasicLit{Kind: token.INT, Value: strconv.Itoa(line)}},
		},
	}
}

func instrumentBlock(fset *token.FileSet, stmts []ast.Stmt) []ast.Stmt {
	out := make([]ast.Stmt, 0, len(stmts)*2)
	for _, st := range stmts {
		ln := fset.Position(st.Pos()).Line
		switch s := st.(type) {
		case *ast.BlockStmt:
			s.List = instrumentBlock(fset, s.List)
			out = append(out, s)
		case *ast.IfStmt:
			out = append(out, makeCovCall("__covHit", ln))
			s.Body.List = instrumentBlock(fset, s.Body.List)
			if s.Else != nil {
				if eIf, ok := s.Else.(*ast.IfStmt); ok {
					eIfs := instrumentBlock(fset, []ast.Stmt{eIf})
					if len(eIfs) == 2 {
						// wrap hit + else-if in block only if needed; actually keep else { hit; if ... }
						s.Else = &ast.BlockStmt{List: eIfs}
					}
				} else if eBlk, ok := s.Else.(*ast.BlockStmt); ok {
					eBlk.List = instrumentBlock(fset, eBlk.List)
				}
			}
			out = append(out, s)
		case *ast.ForStmt:
			out = append(out, makeCovCall("__covHit", ln))
			s.Body.List = instrumentBlock(fset, s.Body.List)
			out = append(out, s)
		case *ast.RangeStmt:
			out = append(out, makeCovCall("__covHit", ln))
			s.Body.List = instrumentBlock(fset, s.Body.List)
			out = append(out, s)
		case *ast.SwitchStmt:
			out = append(out, makeCovCall("__covHit", ln))
			for _, cs := range s.Body.List {
				if cc, ok := cs.(*ast.CaseClause); ok {
					cc.Body = instrumentBlock(fset, cc.Body)
				}
			}
			out = append(out, s)
		case *ast.ReturnStmt:
			out = append(out, makeCovCall("__covHit", ln), makeCovCall("__covRet", ln), s)
		default:
			out = append(out, makeCovCall("__covHit", ln), s)
		}
	}
	return out
}

func handleInstrument(raw []byte) {
	var req struct {
		Source string `json:"source"`
	}
	if err := json.Unmarshal(raw, &req); err != nil {
		fmt.Fprintf(os.Stderr, "json error: %v\n", err)
		os.Exit(1)
	}
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "target.go", req.Source, 0)
	if err != nil {
		fmt.Fprintf(os.Stderr, "parse error: %v\n", err)
		os.Exit(1)
	}
	for _, decl := range file.Decls {
		if fn, ok := decl.(*ast.FuncDecl); ok && fn.Body != nil {
			fn.Body.List = instrumentBlock(fset, fn.Body.List)
		}
	}
	var buf bytes.Buffer
	if err := printer.Fprint(&buf, fset, file); err != nil {
		fmt.Fprintf(os.Stderr, "print error: %v\n", err)
		os.Exit(1)
	}
	buf.WriteString("\nvar __covLines = map[int]bool{}\nvar __covRetLine = 0\nfunc __covHit(l int) { __covLines[l] = true }\nfunc __covRet(l int) { __covRetLine = l }\n")
	_ = json.NewEncoder(os.Stdout).Encode(map[string]string{"source": buf.String()})
}

func countFieldList(fl *ast.FieldList) int {
	if fl == nil {
		return 0
	}
	n := 0
	for _, f := range fl.List {
		if len(f.Names) == 0 {
			n++
		} else {
			n += len(f.Names)
		}
	}
	return n
}

func handleStructure(raw []byte) {
	var req struct {
		Before       string `json:"before"`
		After        string `json:"after"`
		Entry        string `json:"entry"`
		RefactorKind string `json:"refactorKind"`
	}
	if err := json.Unmarshal(raw, &req); err != nil {
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"ok": false, "reason": "bad_json"})
		return
	}
	fsetB := token.NewFileSet()
	fileB, errB := parser.ParseFile(fsetB, "before.go", req.Before, 0)
	fsetA := token.NewFileSet()
	fileA, errA := parser.ParseFile(fsetA, "after.go", req.After, 0)
	if errB != nil || errA != nil {
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"ok": false, "reason": "parse_error"})
		return
	}

	var bTarget, aTarget *ast.FuncDecl
	beforeFuncs := map[string]*ast.FuncDecl{}
	afterFuncs := map[string]*ast.FuncDecl{}
	for _, d := range fileB.Decls {
		if fn, ok := d.(*ast.FuncDecl); ok && fn.Body != nil {
			beforeFuncs[fn.Name.Name] = fn
			if fn.Name.Name == req.Entry {
				bTarget = fn
			}
		}
	}
	for _, d := range fileA.Decls {
		if fn, ok := d.(*ast.FuncDecl); ok && fn.Body != nil {
			afterFuncs[fn.Name.Name] = fn
			if fn.Name.Name == req.Entry {
				aTarget = fn
			}
		}
	}
	if bTarget == nil || aTarget == nil {
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"ok": false, "reason": "missing_entry"})
		return
	}
	if countFieldList(bTarget.Type.Params) != countFieldList(aTarget.Type.Params) ||
		countFieldList(bTarget.Type.Results) != countFieldList(aTarget.Type.Results) {
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"ok": false, "reason": "signature_changed"})
		return
	}

	normBefore := strings.Join(strings.Fields(formatNode(fsetB, bTarget)), " ")
	normAfter := strings.Join(strings.Fields(formatNode(fsetA, aTarget)), " ")
	fullBefore := strings.Join(strings.Fields(formatNode(fsetB, fileB)), " ")
	fullAfter := strings.Join(strings.Fields(formatNode(fsetA, fileA)), " ")
	if fullBefore == fullAfter || normBefore == normAfter {
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"ok": false, "reason": "noop_edit"})
		return
	}

	mb := computeGoMetrics(bTarget)
	ma := computeGoMetrics(aTarget)

	called := map[string]bool{}
	ast.Inspect(aTarget.Body, func(n ast.Node) bool {
		if ce, ok := n.(*ast.CallExpr); ok {
			if id, ok := ce.Fun.(*ast.Ident); ok {
				called[id.Name] = true
			}
		}
		return true
	})
	foundHelper := false
	for name := range afterFuncs {
		if name != req.Entry && called[name] {
			if _, existed := beforeFuncs[name]; !existed || len(afterFuncs) > len(beforeFuncs) {
				foundHelper = true
				break
			}
		}
	}

	switch req.RefactorKind {
	case "guard_clauses":
		if ma.IfNestingDepth >= mb.IfNestingDepth {
			_ = json.NewEncoder(os.Stdout).Encode(map[string]any{
				"ok":     false,
				"reason": fmt.Sprintf("ifNestingDepth did not decrease (before=%d, after=%d)", mb.IfNestingDepth, ma.IfNestingDepth),
			})
			return
		}
	case "consolidate_dispatch":
		consolidated := ma.IfCount <= mb.IfCount-2 || ((ma.HasSwitchOrMap || foundHelper) && ma.IfCount < mb.IfCount)
		if !consolidated {
			_ = json.NewEncoder(os.Stdout).Encode(map[string]any{
				"ok":     false,
				"reason": fmt.Sprintf("conditional branches not consolidated (ifCount before=%d, after=%d)", mb.IfCount, ma.IfCount),
			})
			return
		}
	case "extract_helper":
		if !foundHelper {
			_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"ok": false, "reason": "missing_extracted_helper_call"})
			return
		}
		reduced := ma.StmtCount <= int(float64(mb.StmtCount)*0.8) || ma.DecisionCount <= mb.DecisionCount-2
		if !reduced {
			_ = json.NewEncoder(os.Stdout).Encode(map[string]any{
				"ok":     false,
				"reason": fmt.Sprintf("caller complexity not reduced (branches before=%d, after=%d; stmts before=%d, after=%d)", mb.DecisionCount, ma.DecisionCount, mb.StmtCount, ma.StmtCount),
			})
			return
		}
	}

	_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"ok": true})
}

func main() {
	mode := flag.String("mode", "inspect", "inspect|instrument|structure")
	flag.Parse()
	raw, err := io.ReadAll(os.Stdin)
	if err != nil {
		fmt.Fprintf(os.Stderr, "read error: %v\n", err)
		os.Exit(1)
	}
	switch *mode {
	case "inspect":
		handleInspect(raw)
	case "instrument":
		handleInstrument(raw)
	case "structure":
		handleStructure(raw)
	default:
		fmt.Fprintf(os.Stderr, "unknown mode: %s\n", *mode)
		os.Exit(1)
	}
}
