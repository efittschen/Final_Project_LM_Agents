// Runs Vespa's own query parser (container-search 8.763.13) on query strings and prints the item tree it builds.
// usage: java -cp "classes:lib/*" QueryParse <type: weakAnd|all|any|web> [simple|opennlp]  < queries.txt
// stdin: one query per line; stdout: one JSON object per line {query, language, tree, items:[{type, index, words}]}
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;

import com.yahoo.language.Linguistics;
import com.yahoo.language.opennlp.OpenNlpLinguistics;
import com.yahoo.language.simple.SimpleLinguistics;
import com.yahoo.prelude.IndexFacts;
import com.yahoo.prelude.query.CompositeItem;
import com.yahoo.prelude.query.Item;
import com.yahoo.prelude.query.PhraseItem;
import com.yahoo.prelude.query.PhraseSegmentItem;
import com.yahoo.prelude.query.TermItem;
import com.yahoo.search.query.QueryType;
import com.yahoo.search.query.parser.Parsable;
import com.yahoo.search.query.parser.Parser;
import com.yahoo.search.query.parser.ParserEnvironment;
import com.yahoo.search.query.parser.ParserFactory;

public class QueryParse {
    static String esc(String s) {
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }

    static void items(Item item, StringBuilder out) {
        if (item instanceof PhraseItem || item instanceof PhraseSegmentItem) {
            var c = (CompositeItem) item;
            var words = new StringBuilder();
            for (int i = 0; i < c.getItemCount(); i++)
                words.append(i > 0 ? "," : "").append(esc(c.getItem(i).toString()));
            out.append(out.length() > 1 ? "," : "").append("{\"type\":").append(esc(item.getClass().getSimpleName()))
               .append(",\"words\":[").append(words).append("]}");
        } else if (item instanceof CompositeItem c) {
            for (int i = 0; i < c.getItemCount(); i++) items(c.getItem(i), out);
        } else {
            String w = item instanceof TermItem t ? t.stringValue() : item.toString();
            out.append(out.length() > 1 ? "," : "").append("{\"type\":").append(esc(item.getClass().getSimpleName()))
               .append(",\"words\":[").append(esc(w)).append("]}");
        }
    }

    public static void main(String[] args) throws Exception {
        Linguistics linguistics = args.length > 1 && args[1].equals("simple") ? new SimpleLinguistics()
                                                                              : new OpenNlpLinguistics();
        var env = new ParserEnvironment().setLinguistics(linguistics).setIndexFacts(new IndexFacts());
        var type = QueryType.from(args[0]);
        var reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        var out = new PrintWriter(System.out, false, StandardCharsets.UTF_8);
        String q;
        while ((q = reader.readLine()) != null) {
            Parser parser = ParserFactory.newInstance(type, env);
            var parsable = new Parsable().setQuery(q);
            String lang = parsable.getOrDetectLanguage(q).languageCode();
            var tree = parser.parse(parsable);
            var sb = new StringBuilder("[");
            if (tree.getRoot() != null) items(tree.getRoot(), sb);
            sb.append("]");
            out.println("{\"query\":" + esc(q) + ",\"language\":" + esc(lang) + ",\"tree\":" + esc(String.valueOf(tree.getRoot()))
                        + ",\"items\":" + sb + "}");
        }
        out.flush();
    }
}
