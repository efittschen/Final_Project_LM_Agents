// Language detection exactly as Vespa's OpenNlpDetector (opennlp-linguistics) does it: OpenNLP 2.5.12, model
// langdetect-183.bin with Vespa's LanguageDetectorFactory, minDiff 0.02, chunkSize 32, maxLength 256, and the
// prediction accepted only if 100 * confidence > threshold (default 2.0). Otherwise Vespa falls back to a script-based
// guess (UNKNOWN for Latin script), which is reported here as "und".
// stdin: one "id<TAB>text" per line; stdout: "id<TAB>top_iso3<TAB>confidence_x100<TAB>decision_iso3"
import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.InputStreamReader;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;

import opennlp.tools.langdetect.LanguageDetectorConfig;
import opennlp.tools.langdetect.LanguageDetectorME;
import opennlp.tools.langdetect.LanguageDetectorModel;
import opennlp.tools.util.ext.ExtensionLoader;

public class VespaLangDetect {
    public static void main(String[] args) throws Exception {
        ExtensionLoader.registerAllowedPackage("com.yahoo.language.opennlp");
        double threshold = args.length > 1 ? Double.parseDouble(args[1]) : 2.0;
        LanguageDetectorME detector;
        try (var in = new FileInputStream(args[0])) {
            detector = new LanguageDetectorME(new LanguageDetectorModel(in));
        }
        LanguageDetectorConfig config = new LanguageDetectorConfig();
        config.setMinDiff(0.02);
        config.setChunkSize(32);
        config.setMaxLength(256);
        var reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        var out = new PrintWriter(System.out, false, StandardCharsets.UTF_8);
        String line;
        while ((line = reader.readLine()) != null) {
            int tab = line.indexOf('\t');
            String id = line.substring(0, tab), text = line.substring(tab + 1);
            String lang = "und";
            double conf = 0;
            if (! text.isEmpty()) {
                var prediction = detector.probingPredictLanguages(text, config).languages()[0];
                lang = prediction.getLang();
                conf = 100.0 * prediction.getConfidence();
            }
            out.println(id + "\t" + lang + "\t" + conf + "\t" + (conf > threshold ? lang : "und"));
        }
        out.flush();
    }
}
