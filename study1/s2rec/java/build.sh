#!/bin/bash
# Builds the Java tools in place: Vespa query parser + tokenizer (Maven) and language detection (OpenNLP).
# Needs JDK 17+ and Maven.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
MAVEN=https://repo1.maven.org/maven2

cd "$here/vespa_query"
mvn -q dependency:copy-dependencies -DoutputDirectory=lib
mkdir -p classes && javac -nowarn -cp "lib/*" -d classes src/*.java

cd "$here/vespa_langdetect"
mkdir -p lib model classes
curl -fsSL -o lib/opennlp-tools-2.5.12.jar $MAVEN/org/apache/opennlp/opennlp-tools/2.5.12/opennlp-tools-2.5.12.jar
curl -fsSL -o lib/slf4j-api-2.0.16.jar $MAVEN/org/slf4j/slf4j-api/2.0.16/slf4j-api-2.0.16.jar
curl -fsSL -o model/langdetect-183.bin https://archive.apache.org/dist/opennlp/models/langdetect/1.8.3/langdetect-183.bin
javac -nowarn -cp "lib/*" -d classes $(find src -name '*.java')
echo "built: $here/vespa_query, $here/vespa_langdetect"
