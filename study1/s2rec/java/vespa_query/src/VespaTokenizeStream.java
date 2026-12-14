// Streaming variant of VespaTokenize: identical processing, output flushed after every input line (for a long-lived
// subprocess).
// Vespa's own tokenization + normalization + stemming (OpenNlpLinguistics, container-search 8.763.13 jars), producing
// the index terms exactly as indexinglanguage's LinguisticsAnnotator does for an index field with the schema defaults
// (stemming: best, normalizing: accent removal, lowercase): recurse into token components, skip non-indexable tokens,
// keep each token's stemmed string (getTokenString). One term per position, so the term count is the field length.
// usage: java -cp "classes:lib/*" VespaTokenize < input   (input: "id<TAB>language tag (en, un, ...)<TAB>text")
// output: "id<TAB>term term term ..."
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

import com.yahoo.language.Language;
import com.yahoo.language.opennlp.OpenNlpLinguistics;
import com.yahoo.language.process.LinguisticsParameters;
import com.yahoo.language.process.StemMode;
import com.yahoo.language.process.Token;

public class VespaTokenizeStream {
    static void terms(Token token, List<String> out) {
        if (! token.isSpecialToken()) {
            if (token.getNumComponents() > 0) {
                for (int i = 0; i < token.getNumComponents(); i++) terms(token.getComponent(i), out);
                return;
            }
            if (! token.isIndexable()) return;
        }
        String term = token.getTokenString();
        if (term == null || term.trim().isEmpty() || term.length() > 1000) return;
        out.add(term.replace(' ', '_'));
    }

    public static void main(String[] args) throws Exception {
        var tokenizer = new OpenNlpLinguistics().getTokenizer();
        var reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        var out = new PrintWriter(System.out, false, StandardCharsets.UTF_8);
        String line;
        while ((line = reader.readLine()) != null) {
            String[] f = line.split("\t", 3);
            Language language = f[1].equals("un") ? Language.UNKNOWN : Language.fromLanguageTag(f[1]);
            var params = new LinguisticsParameters(language, StemMode.BEST, true, true);
            List<String> terms = new ArrayList<>();
            for (Token t : tokenizer.tokenize(f.length > 2 ? f[2] : "", params)) terms(t, terms);
            out.println(f[0] + "\t" + String.join(" ", terms));
            out.flush();
        }
        out.flush();
    }
}
