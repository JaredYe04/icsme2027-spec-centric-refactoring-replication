import com.sun.source.tree.*;
import com.sun.source.util.*;
import javax.lang.model.element.Modifier;
import javax.tools.*;
import java.io.*;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.regex.*;

/**
 * JDK 21 Java AST inspection, line-coverage instrumentation, and structural check tool
 * for Study 3 crosslang benchmark.
 */
public class JavaHarness {

    private static final Set<String> SUPPORTED_TYPES = Set.of(
        "boolean", "int", "long", "double", "float", "char", "byte", "short",
        "String", "CharSequence", "Integer", "Boolean", "Long", "Double",
        "int[]", "String[]", "char[]", "byte[]", "long[]", "double[]", "boolean[]"
    );

    private static final Set<String> JAVA_LANG_TYPES = Set.of(
        "String", "CharSequence", "StringBuilder", "StringBuffer", "Character",
        "Integer", "Long", "Double", "Float", "Boolean", "Byte", "Short",
        "Math", "StrictMath", "Number", "Object", "System", "Comparable",
        "IllegalArgumentException", "IllegalStateException", "IndexOutOfBoundsException",
        "NullPointerException", "ArithmeticException", "UnsupportedOperationException",
        "NumberFormatException", "RuntimeException", "Exception", "Throwable",
        "Arrays", "Collections", "Objects", "List", "ArrayList", "Map", "HashMap",
        "Set", "HashSet", "Pattern", "Matcher", "Locale", "StandardCharsets"
    );

    private static final class MemFile extends SimpleJavaFileObject {
        final String content;
        MemFile(String name, String content) {
            super(URI.create("string:///" + name), Kind.SOURCE);
            this.content = content;
        }
        @Override
        public CharSequence getCharContent(boolean ig) {
            return content;
        }
    }

    private static JavaFileManager discardClassManager(StandardJavaFileManager base) {
        return new ForwardingJavaFileManager<StandardJavaFileManager>(base) {
            @Override
            public JavaFileObject getJavaFileForOutput(
                Location location, String className, JavaFileObject.Kind kind, FileObject sibling
            ) {
                return new SimpleJavaFileObject(URI.create("mem:///" + className + kind.extension), kind) {
                    @Override
                    public OutputStream openOutputStream() {
                        return OutputStream.nullOutputStream();
                    }
                };
            }
        };
    }

    private static final class Edit implements Comparable<Edit> {
        final long start;
        final long end;
        final String text;
        Edit(long start, long end, String text) {
            this.start = start;
            this.end = end;
            this.text = text;
        }
        @Override
        public int compareTo(Edit o) {
            int cmp = Long.compare(o.start, this.start);
            return cmp != 0 ? cmp : Long.compare(o.end, this.end);
        }
    }

    private static int[] computeMetrics(MethodTree method) {
        final int[] dec = {0};
        final int[] bools = {0};
        final int[] maxDepth = {0};
        final int[] ifNestingDepth = {0};
        final int[] ifCount = {0};
        final int[] stmtCount = {0};
        final int[] hasSwitchOrMap = {0};

        new TreeScanner<Void, int[]>() {
            private void enter(int d, int ifD) {
                if (d > maxDepth[0]) maxDepth[0] = d;
                if (ifD > ifNestingDepth[0]) ifNestingDepth[0] = ifD;
            }
            @Override
            public Void visitVariable(VariableTree n, int[] d) { stmtCount[0]++; return super.visitVariable(n, d); }
            @Override
            public Void visitExpressionStatement(ExpressionStatementTree n, int[] d) { stmtCount[0]++; return super.visitExpressionStatement(n, d); }
            @Override
            public Void visitReturn(ReturnTree n, int[] d) { stmtCount[0]++; return super.visitReturn(n, d); }
            @Override
            public Void visitThrow(ThrowTree n, int[] d) { stmtCount[0]++; return super.visitThrow(n, d); }
            @Override
            public Void visitNewClass(NewClassTree n, int[] d) {
                String id = n.getIdentifier().toString();
                if (id.contains("Map")) hasSwitchOrMap[0] = 1;
                return super.visitNewClass(n, d);
            }
            @Override
            public Void visitIf(IfTree n, int[] d) {
                dec[0]++;
                ifCount[0]++;
                stmtCount[0]++;
                bools[0] += countBoolOps(n.getCondition());
                int[] nd = new int[]{d[0] + 1, d[1] + 1};
                enter(nd[0], nd[1]);
                scan(n.getThenStatement(), nd);
                StatementTree el = n.getElseStatement();
                if (el instanceof IfTree) {
                    scan(el, d);
                } else if (el != null) {
                    scan(el, nd);
                }
                return null;
            }
            @Override
            public Void visitSwitch(SwitchTree n, int[] d) {
                hasSwitchOrMap[0] = 1;
                stmtCount[0]++;
                int[] nd = new int[]{d[0] + 1, d[1]};
                enter(nd[0], nd[1]);
                for (CaseTree c : n.getCases()) {
                    if (c.getExpressions() != null && !c.getExpressions().isEmpty()) {
                        dec[0]++;
                    }
                    scan(c.getStatements(), nd);
                }
                return null;
            }
            @Override
            public Void visitForLoop(ForLoopTree n, int[] d) {
                dec[0]++;
                stmtCount[0]++;
                bools[0] += countBoolOps(n.getCondition());
                int[] nd = new int[]{d[0] + 1, d[1]};
                enter(nd[0], nd[1]);
                return scan(n.getStatement(), nd);
            }
            @Override
            public Void visitEnhancedForLoop(EnhancedForLoopTree n, int[] d) {
                dec[0]++;
                stmtCount[0]++;
                int[] nd = new int[]{d[0] + 1, d[1]};
                enter(nd[0], nd[1]);
                return scan(n.getStatement(), nd);
            }
            @Override
            public Void visitWhileLoop(WhileLoopTree n, int[] d) {
                dec[0]++;
                stmtCount[0]++;
                bools[0] += countBoolOps(n.getCondition());
                int[] nd = new int[]{d[0] + 1, d[1]};
                enter(nd[0], nd[1]);
                return scan(n.getStatement(), nd);
            }
            @Override
            public Void visitDoWhileLoop(DoWhileLoopTree n, int[] d) {
                dec[0]++;
                stmtCount[0]++;
                bools[0] += countBoolOps(n.getCondition());
                int[] nd = new int[]{d[0] + 1, d[1]};
                enter(nd[0], nd[1]);
                return scan(n.getStatement(), nd);
            }
            @Override
            public Void visitTry(TryTree n, int[] d) {
                stmtCount[0]++;
                int[] nd = new int[]{d[0] + 1, d[1]};
                enter(nd[0], nd[1]);
                scan(n.getBlock(), nd);
                for (CatchTree c : n.getCatches()) {
                    dec[0]++;
                    scan(c.getBlock(), nd);
                }
                scan(n.getFinallyBlock(), nd);
                return null;
            }
            @Override
            public Void visitConditionalExpression(ConditionalExpressionTree n, int[] d) {
                dec[0]++;
                bools[0] += countBoolOps(n.getCondition());
                int[] nd = new int[]{d[0] + 1, d[1]};
                enter(nd[0], nd[1]);
                return super.visitConditionalExpression(n, nd);
            }
        }.scan(method.getBody(), new int[]{0, 0});

        return new int[]{dec[0], 1 + dec[0] + bools[0], maxDepth[0], ifCount[0], stmtCount[0], hasSwitchOrMap[0], ifNestingDepth[0]};
    }

    private static int countBoolOps(ExpressionTree expr) {
        if (expr == null) return 0;
        final int[] count = {0};
        new TreeScanner<Void, Void>() {
            @Override
            public Void visitBinary(BinaryTree n, Void p) {
                if (n.getKind() == Tree.Kind.CONDITIONAL_AND || n.getKind() == Tree.Kind.CONDITIONAL_OR) {
                    count[0]++;
                }
                return super.visitBinary(n, p);
            }
        }.scan(expr, null);
        return count[0];
    }

    private static String normalizeType(String rawType) {
        return switch (rawType) {
            case "boolean", "Boolean" -> "bool";
            case "int", "long", "short", "byte", "Integer", "Long" -> "int";
            case "double", "float", "Double" -> "float";
            case "String", "CharSequence", "char" -> "str";
            case "int[]" -> "list_int";
            case "long[]" -> "list_int";
            case "double[]" -> "list";
            case "boolean[]" -> "list";
            case "String[]" -> "list_str";
            case "char[]" -> "str";
            case "byte[]" -> "list_int";
            default -> "any";
        };
    }

    private static String cleanTypeText(Tree typeTree) {
        if (typeTree == null) return "void";
        String s = typeTree.toString().replaceAll("\\s+", " ").trim();
        if (s.endsWith("...")) {
            s = s.substring(0, s.length() - 3).trim() + "[]";
        }
        return s;
    }

    private static void handleInspect(String tsvPath) throws Exception {
        List<String> lines = Files.readAllLines(Path.of(tsvPath), StandardCharsets.UTF_8);
        JavaCompiler comp = ToolProvider.getSystemJavaCompiler();
        DiagnosticCollector<JavaFileObject> diags = new DiagnosticCollector<>();

        int filesScanned = 0;
        int functionsScanned = 0;
        int passedComplexity = 0;
        int passedSelfContained = 0;
        List<String> candidateJsons = new ArrayList<>();

        try (StandardJavaFileManager fm = comp.getStandardFileManager(diags, null, StandardCharsets.UTF_8)) {
            for (String line : lines) {
                if (line.isBlank()) continue;
                String[] cols = line.split("\t", 5);
                if (cols.length < 5) continue;
                String id = cols[0];
                String repo = cols[1];
                String relPath = cols[2];
                String kind = cols[3]; // "snippet" or "whole"
                String rawSrc = new String(Base64.getDecoder().decode(cols[4]), StandardCharsets.UTF_8);
                filesScanned++;

                String parseSrc = kind.equals("snippet") ? ("class W {\n" + rawSrc + "\n}") : rawSrc;
                JavacTask task = (JavacTask) comp.getTask(
                    null, fm, new DiagnosticCollector<>(), List.of(), null,
                    List.of(new MemFile("W.java", parseSrc))
                );
                CompilationUnitTree cu;
                try {
                    cu = task.parse().iterator().next();
                } catch (Exception ex) {
                    continue;
                }
                SourcePositions pos = Trees.instance(task).getSourcePositions();
                LineMap lm = cu.getLineMap();

                List<String> stdImports = new ArrayList<>();
                for (ImportTree imp : cu.getImports()) {
                    String impTxt = imp.toString().trim();
                    if (impTxt.startsWith("import java.")) {
                        stdImports.add(impTxt);
                    }
                }

                for (Tree td : cu.getTypeDecls()) {
                    if (!(td instanceof ClassTree ct)) continue;
                    String enclosingClass = ct.getSimpleName() != null ? ct.getSimpleName().toString() : "";
                    // Collect simple static constants and static helper methods from class
                    Map<String, String> staticConsts = new LinkedHashMap<>();
                    Map<String, MethodTree> staticHelpers = new LinkedHashMap<>();
                    Map<String, String> staticHelperTexts = new LinkedHashMap<>();
                    for (Tree mem : ct.getMembers()) {
                        if (mem instanceof VariableTree vt) {
                            Set<Modifier> mods = vt.getModifiers().getFlags();
                            if (mods.contains(Modifier.STATIC) && mods.contains(Modifier.FINAL) && vt.getInitializer() != null) {
                                String vtType = cleanTypeText(vt.getType());
                                if (SUPPORTED_TYPES.contains(vtType) || vtType.equals("Pattern")
                                    || vtType.startsWith("Set<") || vtType.startsWith("Map<") || vtType.startsWith("List<")
                                    || vtType.endsWith("[][]")) {
                                    long s = pos.getStartPosition(cu, vt);
                                    long e = pos.getEndPosition(cu, vt);
                                    if (s >= 0 && e > s && (e - s) < 1500) {
                                        String decl = parseSrc.substring((int) s, (int) e).trim();
                                        if (!decl.endsWith(";")) decl += ";";
                                        decl = decl.replaceFirst("^(public|protected|private)\\s+", "private ");
                                        if (!decl.startsWith("private ")) decl = "private " + decl;
                                        staticConsts.put(vt.getName().toString(), decl);
                                    }
                                }
                            }
                        } else if (mem instanceof MethodTree hmt && hmt.getBody() != null && hmt.getReturnType() != null) {
                            if (hmt.getModifiers().getFlags().contains(Modifier.STATIC)) {
                                long hs = pos.getStartPosition(cu, hmt);
                                long he = pos.getEndPosition(cu, hmt);
                                if (hs >= 0 && he > hs && (he - hs) < 2500) {
                                    String hName = hmt.getName().toString();
                                    staticHelpers.putIfAbsent(hName, hmt);
                                    staticHelperTexts.putIfAbsent(hName, parseSrc.substring((int) hs, (int) he));
                                }
                            }
                        }
                    }

                    for (Tree mem : ct.getMembers()) {
                        if (!(mem instanceof MethodTree mt) || mt.getBody() == null) continue;
                        if (mt.getReturnType() == null) continue; // skip constructors
                        functionsScanned++;

                        if (!mt.getTypeParameters().isEmpty()) continue;

                        long mStart = pos.getStartPosition(cu, mt);
                        long mEnd = pos.getEndPosition(cu, mt);
                        if (mStart < 0 || mEnd <= mStart) continue;
                        long startLine = lm.getLineNumber(mStart);
                        long endLine = lm.getLineNumber(mEnd);
                        long lineCount = endLine - startLine + 1;
                        if (lineCount < 8 || lineCount > 140) continue;

                        int[] metrics = computeMetrics(mt);
                        if (metrics[0] < 5 && !(metrics[1] >= 6 && metrics[0] >= 4)) continue;
                        passedComplexity++;

                        String retType = cleanTypeText(mt.getReturnType());
                        if (!SUPPORTED_TYPES.contains(retType)) continue;

                        List<? extends VariableTree> params = mt.getParameters();
                        if (params.size() < 1 || params.size() > 4) continue;
                        boolean paramsOk = true;
                        List<String> paramEntries = new ArrayList<>();
                        Set<String> boundNames = new HashSet<>();
                        boundNames.add(mt.getName().toString());
                        for (VariableTree vt : params) {
                            String pt = cleanTypeText(vt.getType());
                            if (!SUPPORTED_TYPES.contains(pt)) {
                                paramsOk = false;
                                break;
                            }
                            String pn = vt.getName().toString();
                            boundNames.add(pn);
                            paramEntries.add("{\"name\":" + jsonStr(pn) + ",\"type\":" + jsonStr(normalizeType(pt)) + ",\"javaType\":" + jsonStr(pt) + "}");
                        }
                        if (!paramsOk) continue;

                        // Allow static or stateless instance methods (cTask.call() verifies zero instance-field dependence)
                        boolean isAbstract = mt.getModifiers().getFlags().contains(Modifier.ABSTRACT);
                        if (isAbstract) continue;

                        String methodText = parseSrc.substring((int) mStart, (int) mEnd);
                        if (methodText.length() > 4800) continue;
                        if (methodText.contains("System.currentTimeMillis") || methodText.contains("System.nanoTime")
                            || methodText.contains("Math.random") || methodText.contains("new Random")
                            || methodText.contains("ThreadLocalRandom") || methodText.contains("Files.")
                            || methodText.contains("new File(") || methodText.contains("this.")) {
                            continue;
                        }

                        // Collect local variable names
                        new TreeScanner<Void, Void>() {
                            @Override
                            public Void visitVariable(VariableTree vt, Void p) {
                                boundNames.add(vt.getName().toString());
                                return super.visitVariable(vt, p);
                            }
                        }.scan(mt.getBody(), null);

                        // Verify no unresolved identifiers; allow up to 3 same-class static helpers
                        final boolean[] selfContained = {true};
                        final Set<String> usedConsts = new LinkedHashSet<>();
                        final Set<String> usedHelpers = new LinkedHashSet<>();
                        final String targetName = mt.getName().toString();
                        new TreeScanner<Void, Void>() {
                            @Override
                            public Void visitMethodInvocation(MethodInvocationTree inv, Void p) {
                                if (inv.getMethodSelect() instanceof IdentifierTree id) {
                                    String cname = id.getName().toString();
                                    if (!cname.equals(targetName)) {
                                        if (staticHelpers.containsKey(cname)) {
                                            usedHelpers.add(cname);
                                        } else {
                                            selfContained[0] = false;
                                        }
                                    }
                                }
                                return super.visitMethodInvocation(inv, p);
                            }
                            @Override
                            public Void visitIdentifier(IdentifierTree id, Void p) {
                                String n = id.getName().toString();
                                if (boundNames.contains(n) || JAVA_LANG_TYPES.contains(n) || staticHelpers.containsKey(n)) {
                                    return null;
                                }
                                if (staticConsts.containsKey(n)) {
                                    usedConsts.add(n);
                                    return null;
                                }
                                if (Character.isUpperCase(n.charAt(0)) || n.equals("java")) {
                                    return null;
                                }
                                selfContained[0] = false;
                                return null;
                            }
                        }.scan(mt.getBody(), null);

                        if (!selfContained[0] || usedHelpers.size() > 5) continue;

                        // 1-hop transitive closure for static helpers & constants used by helpers
                        Set<String> allHelpers = new LinkedHashSet<>(usedHelpers);
                        for (String hname : new ArrayList<>(usedHelpers)) {
                            MethodTree hmt = staticHelpers.get(hname);
                            if (hmt == null) continue;
                            new TreeScanner<Void, Void>() {
                                @Override
                                public Void visitMethodInvocation(MethodInvocationTree inv, Void p) {
                                    if (inv.getMethodSelect() instanceof IdentifierTree id) {
                                        String sub = id.getName().toString();
                                        if (!sub.equals(targetName) && staticHelpers.containsKey(sub)) {
                                            allHelpers.add(sub);
                                        }
                                    }
                                    return super.visitMethodInvocation(inv, p);
                                }
                                @Override
                                public Void visitIdentifier(IdentifierTree id, Void p) {
                                    String n = id.getName().toString();
                                    if (staticConsts.containsKey(n)) usedConsts.add(n);
                                    return null;
                                }
                            }.scan(hmt.getBody(), null);
                        }
                        if (allHelpers.size() > 5) continue;

                        // Strip leading annotations like @Override and normalize visibility to public static
                        long modStart = pos.getStartPosition(cu, mt.getModifiers());
                        long modEnd = pos.getEndPosition(cu, mt.getModifiers());
                        String bodyAndSig = (modEnd > mStart && modEnd <= mEnd)
                            ? parseSrc.substring((int) modEnd, (int) mEnd).trim()
                            : methodText.trim();
                        String normMethod = "public static " + bodyAndSig;

                        StringBuilder standalone = new StringBuilder();
                        standalone.append("import java.util.*;\n");
                        standalone.append("import java.util.regex.*;\n");
                        standalone.append("import java.math.*;\n");
                        standalone.append("import java.nio.charset.StandardCharsets;\n");
                        for (String imp : stdImports) {
                            if (!imp.equals("import java.util.*;") && !imp.equals("import java.util.regex.*;") && !imp.equals("import java.math.*;")) {
                                standalone.append(imp).append("\n");
                            }
                        }
                        standalone.append("\npublic class Solution {\n");
                        for (String cname : usedConsts) {
                            standalone.append("    ").append(staticConsts.get(cname)).append("\n");
                        }
                        standalone.append("    ").append(normMethod.replace("\n", "\n    ")).append("\n");
                        for (String hname : allHelpers) {
                            String htxt = staticHelperTexts.get(hname);
                            if (htxt != null) {
                                standalone.append("\n    ").append(htxt.replace("\n", "\n    ")).append("\n");
                            }
                        }
                        standalone.append("}\n");

                        String candidateSrc = standalone.toString();
                        if (!enclosingClass.isEmpty() && !enclosingClass.equals("Solution")) {
                            candidateSrc = candidateSrc.replaceAll("\\b" + Pattern.quote(enclosingClass) + "\\.", "Solution.");
                        }
                        // Verify standalone source actually compiles in memory with JDK 21!
                        DiagnosticCollector<JavaFileObject> cDiags = new DiagnosticCollector<>();
                        try (JavaFileManager nullFm = discardClassManager(fm)) {
                            JavacTask cTask = (JavacTask) comp.getTask(
                                null, nullFm, cDiags, List.of("-proc:none"), null,
                                List.of(new MemFile("Solution.java", candidateSrc))
                            );
                            boolean compiled = Boolean.TRUE.equals(cTask.call());
                            if (!compiled) continue;
                        }

                        passedSelfContained++;
                        StringBuilder jb = new StringBuilder();
                        jb.append("{");
                        jb.append("\"id\":").append(jsonStr(id)).append(",");
                        jb.append("\"repo\":").append(jsonStr(repo)).append(",");
                        jb.append("\"path\":").append(jsonStr(relPath)).append(",");
                        jb.append("\"language\":\"java\",");
                        jb.append("\"entry\":").append(jsonStr("Solution." + mt.getName().toString())).append(",");
                        jb.append("\"shortEntry\":").append(jsonStr(mt.getName().toString())).append(",");
                        jb.append("\"source\":").append(jsonStr(candidateSrc)).append(",");
                        jb.append("\"params\":[").append(String.join(",", paramEntries)).append("],");
                        jb.append("\"returnType\":").append(jsonStr(retType)).append(",");
                        jb.append("\"metrics\":{")
                          .append("\"decisionCount\":").append(metrics[0]).append(",")
                          .append("\"cyclomaticComplexity\":").append(metrics[1]).append(",")
                          .append("\"maxNestingDepth\":").append(metrics[2]).append(",")
                          .append("\"ifNestingDepth\":").append(metrics[6]).append(",")
                          .append("\"ifCount\":").append(metrics[3]).append(",")
                          .append("\"stmtCount\":").append(metrics[4]).append(",")
                          .append("\"hasSwitchOrMap\":").append(metrics[5] != 0 ? "true" : "false").append("},");
                        jb.append("\"lineCount\":").append(lineCount);
                        jb.append("}");
                        candidateJsons.add(jb.toString());
                    }
                }
            }
        }

        StringBuilder out = new StringBuilder();
        out.append("{");
        out.append("\"stats\":{")
           .append("\"filesScanned\":").append(filesScanned).append(",")
           .append("\"functionsScanned\":").append(functionsScanned).append(",")
           .append("\"passedComplexity\":").append(passedComplexity).append(",")
           .append("\"passedSelfContained\":").append(passedSelfContained).append("},");
        out.append("\"candidates\":[").append(String.join(",", candidateJsons)).append("]");
        out.append("}");
        System.out.print(out.toString());
    }

    private static void handleInstrument(String source) throws Exception {
        JavaCompiler comp = ToolProvider.getSystemJavaCompiler();
        DiagnosticCollector<JavaFileObject> diags = new DiagnosticCollector<>();
        List<Edit> edits = new ArrayList<>();

        try (StandardJavaFileManager fm = comp.getStandardFileManager(diags, null, StandardCharsets.UTF_8)) {
            JavacTask task = (JavacTask) comp.getTask(
                null, fm, diags, List.of(), null,
                List.of(new MemFile("Solution.java", source))
            );
            CompilationUnitTree cu = task.parse().iterator().next();
            SourcePositions pos = Trees.instance(task).getSourcePositions();
            LineMap lm = cu.getLineMap();

            new TreeScanner<Void, Void>() {
                private long lineOf(Tree t) {
                    long p = pos.getStartPosition(cu, t);
                    return p < 0 ? 1 : lm.getLineNumber(p);
                }

                private void hitBefore(Tree t) {
                    long s = pos.getStartPosition(cu, t);
                    if (s >= 0) edits.add(new Edit(s, s, "__Cov.h(" + lineOf(t) + "); "));
                }

                private void wrapBranch(StatementTree st) {
                    if (st == null) return;
                    if (st instanceof BlockTree bt) {
                        walkBlock(bt);
                        return;
                    }
                    long s = pos.getStartPosition(cu, st);
                    long e = pos.getEndPosition(cu, st);
                    if (s < 0 || e < s) return;
                    long ln = lineOf(st);
                    if (st instanceof ReturnTree) {
                        edits.add(new Edit(s, s, "{ __Cov.h(" + ln + "); __Cov.r(" + ln + "); "));
                        edits.add(new Edit(e, e, " }"));
                    } else {
                        edits.add(new Edit(s, s, "{ __Cov.h(" + ln + "); "));
                        edits.add(new Edit(e, e, " }"));
                        walkSub(st);
                    }
                }

                private void walkIf(IfTree it) {
                    wrapBranch(it.getThenStatement());
                    wrapBranch(it.getElseStatement());
                }

                private void walkSub(StatementTree st) {
                    if (st instanceof IfTree it) {
                        walkIf(it);
                    } else if (st instanceof ForLoopTree fl) {
                        wrapBranch(fl.getStatement());
                    } else if (st instanceof EnhancedForLoopTree efl) {
                        wrapBranch(efl.getStatement());
                    } else if (st instanceof WhileLoopTree wl) {
                        wrapBranch(wl.getStatement());
                    } else if (st instanceof DoWhileLoopTree dwl) {
                        wrapBranch(dwl.getStatement());
                    } else if (st instanceof LabeledStatementTree ls) {
                        wrapBranch(ls.getStatement());
                    } else if (st instanceof SwitchTree sw) {
                        for (CaseTree ct : sw.getCases()) {
                            if (ct.getStatements() != null) {
                                for (StatementTree cs : ct.getStatements()) {
                                    walkStmt(cs);
                                }
                            } else if (ct.getBody() instanceof BlockTree bt) {
                                walkBlock(bt);
                            }
                        }
                    } else if (st instanceof TryTree tt) {
                        walkBlock(tt.getBlock());
                        for (CatchTree c : tt.getCatches()) walkBlock(c.getBlock());
                        if (tt.getFinallyBlock() != null) walkBlock(tt.getFinallyBlock());
                    }
                }

                private void walkStmt(StatementTree st) {
                    if (st == null) return;
                    if (st instanceof BlockTree bt) {
                        walkBlock(bt);
                        return;
                    }
                    hitBefore(st);
                    if (st instanceof ReturnTree rt) {
                        long s = pos.getStartPosition(cu, rt);
                        if (s >= 0) edits.add(new Edit(s, s, "__Cov.r(" + lineOf(rt) + "); "));
                        return;
                    }
                    walkSub(st);
                }

                private void walkBlock(BlockTree bt) {
                    if (bt == null) return;
                    for (StatementTree st : bt.getStatements()) {
                        walkStmt(st);
                    }
                }

                @Override
                public Void visitMethod(MethodTree mt, Void p) {
                    if (mt.getBody() != null) {
                        walkBlock(mt.getBody());
                    }
                    return null;
                }
            }.scan(cu, null);
        }

        Collections.sort(edits);
        StringBuilder sb = new StringBuilder(source);
        for (Edit ed : edits) {
            sb.replace((int) ed.start, (int) ed.end, ed.text);
        }
        System.out.print("{\"source\":" + jsonStr(sb.toString()) + "}");
    }

    private static void handleStructure(String raw) throws Exception {
        // TSV: base64(before) \t base64(after) \t entry \t refactorKind
        String[] parts = raw.split("\t", 4);
        if (parts.length < 4) {
            System.out.print("{\"ok\":false,\"reason\":\"bad_input\"}");
            return;
        }
        String before = new String(Base64.getDecoder().decode(parts[0]), StandardCharsets.UTF_8);
        String after = new String(Base64.getDecoder().decode(parts[1]), StandardCharsets.UTF_8);
        String entry = parts[2].trim();
        String shortEntry = entry.contains(".") ? entry.substring(entry.lastIndexOf('.') + 1) : entry;
        String refactorKind = parts[3].trim();

        JavaCompiler comp = ToolProvider.getSystemJavaCompiler();
        DiagnosticCollector<JavaFileObject> diagsB = new DiagnosticCollector<>();
        DiagnosticCollector<JavaFileObject> diagsA = new DiagnosticCollector<>();
        try (StandardJavaFileManager fm = comp.getStandardFileManager(null, null, StandardCharsets.UTF_8)) {
            JavacTask tB = (JavacTask) comp.getTask(null, fm, diagsB, List.of(), null, List.of(new MemFile("Solution.java", before)));
            CompilationUnitTree cuB = tB.parse().iterator().next();

            JavacTask tA = (JavacTask) comp.getTask(null, fm, diagsA, List.of("-proc:none"), null, List.of(new MemFile("Solution.java", after)));
            CompilationUnitTree cuA = tA.parse().iterator().next();
            boolean hasSyntaxErr = diagsA.getDiagnostics().stream().anyMatch(d -> d.getKind() == Diagnostic.Kind.ERROR);
            if (hasSyntaxErr) {
                System.out.print("{\"ok\":false,\"reason\":\"syntax_error\"}");
                return;
            }
            try (JavaFileManager nullFm = discardClassManager(fm)) {
                DiagnosticCollector<JavaFileObject> cDiags = new DiagnosticCollector<>();
                JavacTask compileTask = (JavacTask) comp.getTask(
                    null, nullFm, cDiags, List.of("-proc:none"), null,
                    List.of(new MemFile("Solution.java", after))
                );
                if (!Boolean.TRUE.equals(compileTask.call())) {
                    System.out.print("{\"ok\":false,\"reason\":\"compile_error\"}");
                    return;
                }
            }

            Map<String, MethodTree> bMethods = new LinkedHashMap<>();
            Map<String, MethodTree> aMethods = new LinkedHashMap<>();
            collectMethods(cuB, bMethods);
            collectMethods(cuA, aMethods);

            MethodTree bTarget = bMethods.get(shortEntry);
            MethodTree aTarget = aMethods.get(shortEntry);
            if (bTarget == null || aTarget == null) {
                System.out.print("{\"ok\":false,\"reason\":\"missing_entry\"}");
                return;
            }
            if (bTarget.getParameters().size() != aTarget.getParameters().size()) {
                System.out.print("{\"ok\":false,\"reason\":\"param_count_changed\"}");
                return;
            }

            String normB = bTarget.toString().replaceAll("\\s+", " ").trim();
            String normA = aTarget.toString().replaceAll("\\s+", " ").trim();
            String fullB = cuB.toString().replaceAll("\\s+", " ").trim();
            String fullA = cuA.toString().replaceAll("\\s+", " ").trim();
            if (normB.equals(normA) || fullB.equals(fullA)) {
                System.out.print("{\"ok\":false,\"reason\":\"noop_edit\"}");
                return;
            }

            int[] mb = computeMetrics(bTarget);
            int[] ma = computeMetrics(aTarget);

            Set<String> calls = new HashSet<>();
            new TreeScanner<Void, Void>() {
                @Override
                public Void visitMethodInvocation(MethodInvocationTree inv, Void p) {
                    String sel = inv.getMethodSelect().toString();
                    if (sel.contains(".")) sel = sel.substring(sel.lastIndexOf('.') + 1);
                    calls.add(sel);
                    return super.visitMethodInvocation(inv, p);
                }
            }.scan(aTarget.getBody(), null);

            boolean foundHelper = false;
            for (String mName : aMethods.keySet()) {
                if (!mName.equals(shortEntry) && calls.contains(mName)) {
                    if (!bMethods.containsKey(mName) || aMethods.size() > bMethods.size()) {
                        foundHelper = true;
                        break;
                    }
                }
            }

            if ("guard_clauses".equals(refactorKind)) {
                if (ma[6] >= mb[6]) {
                    System.out.print("{\"ok\":false,\"reason\":" + jsonStr("ifNestingDepth did not decrease (before=" + mb[6] + ", after=" + ma[6] + ")") + "}");
                    return;
                }
            } else if ("consolidate_dispatch".equals(refactorKind)) {
                boolean consolidated = ma[3] <= mb[3] - 2 || ((ma[5] != 0 || foundHelper) && ma[3] < mb[3]);
                if (!consolidated) {
                    System.out.print("{\"ok\":false,\"reason\":" + jsonStr("conditional branches not consolidated (ifCount before=" + mb[3] + ", after=" + ma[3] + ")") + "}");
                    return;
                }
            } else if ("extract_helper".equals(refactorKind)) {
                if (!foundHelper) {
                    System.out.print("{\"ok\":false,\"reason\":\"missing_extracted_helper_call\"}");
                    return;
                }
                boolean reduced = ma[4] <= (int) (mb[4] * 0.8) || ma[0] <= mb[0] - 2;
                if (!reduced) {
                    System.out.print("{\"ok\":false,\"reason\":" + jsonStr("caller complexity not reduced (branches before=" + mb[0] + ", after=" + ma[0] + "; stmts before=" + mb[4] + ", after=" + ma[4] + ")") + "}");
                    return;
                }
            }
            System.out.print("{\"ok\":true}");
        }
    }

    private static void collectMethods(CompilationUnitTree cu, Map<String, MethodTree> out) {
        new TreeScanner<Void, Void>() {
            @Override
            public Void visitMethod(MethodTree mt, Void p) {
                if (mt.getBody() != null && mt.getReturnType() != null) {
                    out.put(mt.getName().toString(), mt);
                }
                return super.visitMethod(mt, p);
            }
        }.scan(cu, null);
    }

    private static String jsonStr(String value) {
        if (value == null) return "null";
        StringBuilder sb = new StringBuilder(value.length() + 4);
        sb.append('"');
        for (int i = 0; i < value.length(); i++) {
            char ch = value.charAt(i);
            switch (ch) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\b' -> sb.append("\\b");
                case '\f' -> sb.append("\\f");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                default -> {
                    if (ch < 0x20) sb.append(String.format("\\u%04x", (int) ch));
                    else sb.append(ch);
                }
            }
        }
        sb.append('"');
        return sb.toString();
    }

    public static void main(String[] args) throws Exception {
        String mode = "inspect";
        String file = "";
        for (int i = 0; i < args.length; i++) {
            if ("--mode".equals(args[i]) && i + 1 < args.length) mode = args[++i];
            else if ("--file".equals(args[i]) && i + 1 < args.length) file = args[++i];
        }
        if ("inspect".equals(mode)) {
            handleInspect(file);
        } else if ("instrument".equals(mode)) {
            String src = new String(System.in.readAllBytes(), StandardCharsets.UTF_8);
            handleInstrument(src);
        } else if ("structure".equals(mode)) {
            String raw = new String(System.in.readAllBytes(), StandardCharsets.UTF_8);
            handleStructure(raw);
        } else {
            throw new IllegalArgumentException("Unknown mode: " + mode);
        }
    }
}
