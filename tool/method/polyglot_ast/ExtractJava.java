import com.sun.source.tree.*;
import com.sun.source.util.*;
import javax.tools.*;
import java.io.*;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.*;

/**
 * Java AST rule and complexity extractor using jdk.compiler's JavacTask API.
 *
 * Reads Java source code from stdin and outputs JSON:
 *   {"entry": ..., "decisions": ..., "complexity": ..., "maxNestingDepth": ..., "rules": [...]}
 */
public class ExtractJava {

    private static final class MemoryJavaFile extends SimpleJavaFileObject {
        private final String content;

        MemoryJavaFile(String name, String content) {
            super(URI.create("string:///" + name), Kind.SOURCE);
            this.content = content;
        }

        @Override
        public CharSequence getCharContent(boolean ignoreEncodingErrors) {
            return content;
        }
    }

    private static final class MethodMatch {
        final String qualifiedName;
        final String shortName;
        final MethodTree node;

        MethodMatch(String qualifiedName, String shortName, MethodTree node) {
            this.qualifiedName = qualifiedName;
            this.shortName = shortName;
            this.node = node;
        }
    }

    private static final class Rule {
        final String when;
        final String action;
        final long line;

        Rule(String when, String action, long line) {
            this.when = when;
            this.action = action;
            this.line = line;
        }
    }

    private final CompilationUnitTree unit;
    private final SourcePositions positions;
    private final LineMap lineMap;
    private int decisions = 0;
    private int boolBranches = 0;
    private int maxNestingDepth = 0;
    private final List<Rule> rules = new ArrayList<>();

    private ExtractJava(CompilationUnitTree unit, SourcePositions positions) {
        this.unit = unit;
        this.positions = positions;
        this.lineMap = unit.getLineMap();
    }

    public static void main(String[] args) throws Exception {
        String entryName = "";
        for (int i = 0; i < args.length; i++) {
            if ("--entry".equals(args[i]) && i + 1 < args.length) {
                entryName = args[++i];
            }
        }

        String source = new String(System.in.readAllBytes(), StandardCharsets.UTF_8);
        JavaCompiler compiler = ToolProvider.getSystemJavaCompiler();
        if (compiler == null) {
            throw new IllegalStateException("JDK compiler (ToolProvider.getSystemJavaCompiler) is unavailable.");
        }

        DiagnosticCollector<JavaFileObject> diagnostics = new DiagnosticCollector<>();
        try (StandardJavaFileManager fm = compiler.getStandardFileManager(diagnostics, null, StandardCharsets.UTF_8)) {
            List<JavaFileObject> files = List.of(new MemoryJavaFile("Input.java", source));
            JavacTask task = (JavacTask) compiler.getTask(null, fm, diagnostics, List.of(), null, files);
            Iterable<? extends CompilationUnitTree> parsed = task.parse();
            CompilationUnitTree unit = parsed.iterator().next();
            Trees trees = Trees.instance(task);

            MethodMatch target = findTargetMethod(unit, entryName);
            ExtractJava analyzer = new ExtractJava(unit, trees.getSourcePositions());
            analyzer.analyzeMethod(target.node);

            System.out.print(analyzer.toJson(target.qualifiedName));
        }
    }

    private static MethodMatch findTargetMethod(CompilationUnitTree unit, String entryName) {
        List<MethodMatch> methods = new ArrayList<>();
        new TreeScanner<Void, String>() {
            @Override
            public Void visitClass(ClassTree node, String owner) {
                String clsName = node.getSimpleName() != null ? node.getSimpleName().toString() : "";
                String nextOwner = clsName.isEmpty() ? owner : (owner.isEmpty() ? clsName : owner + "." + clsName);
                return super.visitClass(node, nextOwner);
            }

            @Override
            public Void visitMethod(MethodTree node, String owner) {
                if (node.getBody() != null) {
                    String shortName = node.getName().toString();
                    String qualified = owner.isEmpty() ? shortName : owner + "." + shortName;
                    methods.add(new MethodMatch(qualified, shortName, node));
                }
                return super.visitMethod(node, owner);
            }
        }.scan(unit, "");

        if (methods.isEmpty()) {
            throw new IllegalArgumentException("No method with a body found in Java source.");
        }
        if (entryName == null || entryName.isEmpty()) {
            return methods.get(0);
        }
        for (MethodMatch m : methods) {
            if (m.qualifiedName.equals(entryName) || m.shortName.equals(entryName)) {
                return m;
            }
        }
        throw new IllegalArgumentException("Entry '" + entryName + "' not found in Java source.");
    }

    private void analyzeMethod(MethodTree method) {
        if (method.getBody() != null) {
            walkStatements(method.getBody().getStatements(), List.of(), 0);
        }
    }

    private void enterDepth(int depth) {
        if (depth > maxNestingDepth) {
            maxNestingDepth = depth;
        }
    }

    private long lineOf(Tree tree) {
        long pos = positions.getStartPosition(unit, tree);
        if (pos < 0 || lineMap == null) {
            return 1;
        }
        return lineMap.getLineNumber(pos);
    }

    private static String compact(Tree tree) {
        if (tree == null) {
            return "";
        }
        return tree.toString().replaceAll("\\s+", " ").trim();
    }

    private static String joinGuards(List<String> guards) {
        return guards.isEmpty() ? "default" : String.join(" && ", guards);
    }

    private static List<String> withGuard(List<String> guards, String extra) {
        List<String> next = new ArrayList<>(guards.size() + 1);
        next.addAll(guards);
        next.add(extra);
        return next;
    }

    private void emit(List<String> guards, String action, Tree node) {
        rules.add(new Rule(joinGuards(guards), action, lineOf(node)));
    }

    private int countBoolOps(ExpressionTree expr) {
        if (expr == null) {
            return 0;
        }
        final int[] count = {0};
        new TreeScanner<Void, Void>() {
            @Override
            public Void visitBinary(BinaryTree node, Void p) {
                Tree.Kind kind = node.getKind();
                if (kind == Tree.Kind.CONDITIONAL_AND || kind == Tree.Kind.CONDITIONAL_OR) {
                    count[0]++;
                }
                return super.visitBinary(node, p);
            }
        }.scan(expr, null);
        return count[0];
    }

    private void scanTernaries(ExpressionTree expr, List<String> guards, int depth) {
        if (expr == null) {
            return;
        }
        new TreeScanner<Void, Void>() {
            @Override
            public Void visitConditionalExpression(ConditionalExpressionTree node, Void p) {
                decisions++;
                boolBranches += countBoolOps(node.getCondition());
                enterDepth(depth + 1);
                String cond = compact(node.getCondition());
                emit(withGuard(guards, cond), compact(node.getTrueExpression()), node);
                emit(withGuard(guards, "!(" + cond + ")"), compact(node.getFalseExpression()), node);
                return null;
            }
        }.scan(expr, null);
    }

    private void walkBranch(StatementTree stmt, List<String> guards, int depth) {
        if (stmt == null) {
            return;
        }
        int before = rules.size();
        walkStatement(stmt, guards, depth);
        if (rules.size() == before) {
            Tree first = stmt;
            if (stmt instanceof BlockTree block && !block.getStatements().isEmpty()) {
                first = block.getStatements().get(0);
            }
            if (!(first instanceof BlockTree)) {
                emit(guards, compact(first), first);
            }
        }
    }

    private void walkBranchStatements(List<? extends StatementTree> stmts, List<String> guards, int depth) {
        if (stmts == null || stmts.isEmpty()) {
            return;
        }
        int before = rules.size();
        walkStatements(stmts, guards, depth);
        if (rules.size() == before) {
            StatementTree first = stmts.get(0);
            emit(guards, compact(first), first);
        }
    }

    private void walkStatements(List<? extends StatementTree> stmts, List<String> guards, int depth) {
        if (stmts == null) {
            return;
        }
        for (StatementTree stmt : stmts) {
            walkStatement(stmt, guards, depth);
        }
    }

    private void walkStatement(StatementTree stmt, List<String> guards, int depth) {
        if (stmt == null) {
            return;
        }
        if (stmt instanceof BlockTree block) {
            walkStatements(block.getStatements(), guards, depth);
        } else if (stmt instanceof IfTree ifTree) {
            walkIf(ifTree, guards, depth, false);
        } else if (stmt instanceof SwitchTree switchTree) {
            walkSwitch(switchTree, guards, depth);
        } else if (stmt instanceof TryTree tryTree) {
            walkTry(tryTree, guards, depth);
        } else if (stmt instanceof ForLoopTree forTree) {
            decisions++;
            boolBranches += countBoolOps(forTree.getCondition());
            int nextDepth = depth + 1;
            enterDepth(nextDepth);
            String cond = forTree.getCondition() != null ? compact(forTree.getCondition()) : "loop";
            walkBranch(forTree.getStatement(), withGuard(guards, "for (" + cond + ")"), nextDepth);
        } else if (stmt instanceof EnhancedForLoopTree eForTree) {
            decisions++;
            int nextDepth = depth + 1;
            enterDepth(nextDepth);
            String label = "for (" + compact(eForTree.getVariable()) + " : " + compact(eForTree.getExpression()) + ")";
            walkBranch(eForTree.getStatement(), withGuard(guards, label), nextDepth);
        } else if (stmt instanceof WhileLoopTree whileTree) {
            decisions++;
            boolBranches += countBoolOps(whileTree.getCondition());
            int nextDepth = depth + 1;
            enterDepth(nextDepth);
            walkBranch(whileTree.getStatement(), withGuard(guards, "while (" + compact(whileTree.getCondition()) + ")"), nextDepth);
        } else if (stmt instanceof DoWhileLoopTree doTree) {
            decisions++;
            boolBranches += countBoolOps(doTree.getCondition());
            int nextDepth = depth + 1;
            enterDepth(nextDepth);
            walkBranch(doTree.getStatement(), withGuard(guards, "do-while (" + compact(doTree.getCondition()) + ")"), nextDepth);
        } else if (stmt instanceof ReturnTree retTree) {
            ExpressionTree expr = retTree.getExpression();
            if (expr instanceof ConditionalExpressionTree condExpr) {
                decisions++;
                boolBranches += countBoolOps(condExpr.getCondition());
                enterDepth(depth + 1);
                String cond = compact(condExpr.getCondition());
                emit(withGuard(guards, cond), "return " + compact(condExpr.getTrueExpression()) + ";", retTree);
                emit(withGuard(guards, "!(" + cond + ")"), "return " + compact(condExpr.getFalseExpression()) + ";", retTree);
            } else if (expr instanceof SwitchExpressionTree switchExpr) {
                walkSwitchExpr(switchExpr, guards, depth, "return ");
            } else {
                scanTernaries(expr, guards, depth);
                emit(guards, compact(retTree), retTree);
            }
        } else if (stmt instanceof ThrowTree throwTree) {
            emit(guards, compact(throwTree), throwTree);
        } else if (stmt instanceof VariableTree varTree) {
            scanTernaries(varTree.getInitializer(), guards, depth);
            if (varTree.getInitializer() instanceof SwitchExpressionTree switchExpr) {
                walkSwitchExpr(switchExpr, guards, depth, varTree.getName() + " = ");
            }
        } else if (stmt instanceof ExpressionStatementTree exprStmt) {
            scanTernaries(exprStmt.getExpression(), guards, depth);
        }
    }

    private void walkIf(IfTree stmt, List<String> guards, int depth, boolean isElseIf) {
        decisions++;
        boolBranches += countBoolOps(stmt.getCondition());
        int nextDepth = isElseIf ? depth : depth + 1;
        enterDepth(nextDepth);

        String cond = stripOuterParens(compact(stmt.getCondition()));
        walkBranch(stmt.getThenStatement(), withGuard(guards, cond), nextDepth);

        StatementTree elseStmt = stmt.getElseStatement();
        if (elseStmt != null) {
            List<String> negGuards = withGuard(guards, "!(" + cond + ")");
            if (elseStmt instanceof IfTree elseIf) {
                walkIf(elseIf, negGuards, nextDepth, true);
            } else {
                walkBranch(elseStmt, negGuards, nextDepth);
            }
        }
    }

    private void walkSwitch(SwitchTree stmt, List<String> guards, int depth) {
        int nextDepth = depth + 1;
        enterDepth(nextDepth);
        String tag = stripOuterParens(compact(stmt.getExpression()));
        for (CaseTree c : stmt.getCases()) {
            List<? extends ExpressionTree> exprs = c.getExpressions();
            String guard;
            if (exprs == null || exprs.isEmpty()) {
                guard = "switch(" + tag + ") default";
            } else {
                decisions++;
                List<String> parts = new ArrayList<>();
                for (ExpressionTree e : exprs) {
                    parts.add(tag + " == " + compact(e));
                }
                guard = String.join(" || ", parts);
            }
            if (c.getStatements() != null) {
                walkBranchStatements(c.getStatements(), withGuard(guards, guard), nextDepth);
            } else if (c.getBody() != null) {
                walkBranch(c.getBody() instanceof StatementTree st ? st : null, withGuard(guards, guard), nextDepth);
                if (!(c.getBody() instanceof StatementTree)) {
                    emit(withGuard(guards, guard), compact(c.getBody()), c);
                }
            }
        }
    }

    private void walkSwitchExpr(SwitchExpressionTree stmt, List<String> guards, int depth, String prefix) {
        int nextDepth = depth + 1;
        enterDepth(nextDepth);
        String tag = stripOuterParens(compact(stmt.getExpression()));
        for (CaseTree c : stmt.getCases()) {
            List<? extends ExpressionTree> exprs = c.getExpressions();
            String guard;
            if (exprs == null || exprs.isEmpty()) {
                guard = "switch(" + tag + ") default";
            } else {
                decisions++;
                List<String> parts = new ArrayList<>();
                for (ExpressionTree e : exprs) {
                    parts.add(tag + " == " + compact(e));
                }
                guard = String.join(" || ", parts);
            }
            List<String> caseGuards = withGuard(guards, guard);
            if (c.getStatements() != null && !c.getStatements().isEmpty()) {
                walkBranchStatements(c.getStatements(), caseGuards, nextDepth);
            } else if (c.getBody() != null) {
                emit(caseGuards, prefix + compact(c.getBody()), c);
            }
        }
    }

    private void walkTry(TryTree stmt, List<String> guards, int depth) {
        int nextDepth = depth + 1;
        enterDepth(nextDepth);
        walkStatements(stmt.getBlock().getStatements(), withGuard(guards, "try"), nextDepth);
        for (CatchTree c : stmt.getCatches()) {
            decisions++;
            String param = compact(c.getParameter());
            walkBranch(c.getBlock(), withGuard(guards, "catch (" + param + ")"), nextDepth);
        }
        if (stmt.getFinallyBlock() != null) {
            walkStatements(stmt.getFinallyBlock().getStatements(), withGuard(guards, "finally"), nextDepth);
        }
    }

    private static String stripOuterParens(String s) {
        if (s.length() >= 2 && s.startsWith("(") && s.endsWith(")")) {
            return s.substring(1, s.length() - 1).trim();
        }
        return s;
    }

    private String toJson(String entry) {
        int complexity = 1 + decisions + boolBranches;
        StringBuilder sb = new StringBuilder();
        sb.append("{");
        sb.append("\"entry\":").append(jsonStr(entry)).append(",");
        sb.append("\"decisions\":").append(decisions).append(",");
        sb.append("\"complexity\":").append(complexity).append(",");
        sb.append("\"maxNestingDepth\":").append(maxNestingDepth).append(",");
        sb.append("\"rules\":[");
        for (int i = 0; i < rules.size(); i++) {
            Rule r = rules.get(i);
            if (i > 0) {
                sb.append(",");
            }
            sb.append("{");
            sb.append("\"when\":").append(jsonStr(r.when)).append(",");
            sb.append("\"action\":").append(jsonStr(r.action)).append(",");
            sb.append("\"line\":").append(r.line);
            sb.append("}");
        }
        sb.append("]}");
        return sb.toString();
    }

    private static String jsonStr(String value) {
        if (value == null) {
            return "null";
        }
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
                    if (ch < 0x20) {
                        sb.append(String.format("\\u%04x", (int) ch));
                    } else {
                        sb.append(ch);
                    }
                }
            }
        }
        sb.append('"');
        return sb.toString();
    }
}
