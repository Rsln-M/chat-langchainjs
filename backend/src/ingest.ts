/* eslint-disable no-process-env */
// import { DocumentInterface } from "@langchain/core/documents";
// import { RecursiveUrlLoader } from "langchain/document_loaders/web/recursive_url";
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";
import { OpenAIEmbeddings } from "@langchain/openai";
// import { Embeddings } from "@langchain/core/embeddings";
import { PostgresRecordManager } from "@langchain/community/indexes/postgres";
// import { SitemapLoader } from "langchain/document_loaders/web/sitemap";
import { index } from "./_index.js";
import { Client } from "pg";
import { PGVectorStore } from "@langchain/community/vectorstores/pgvector"; 
import {config} from "./config.js"
import { CheerioWebBaseLoader } from "@langchain/community/document_loaders/web/cheerio";
import { Document } from "@langchain/core/documents";
import { XMLParser } from "fast-xml-parser";

/**
 * Load all of the LangSmith documentation via the
 * `RecursiveUrlLoader` and return the documents.
 * @returns {Promise<Array<DocumentInterface>>}
 */
// async function loadLangSmithDocs(): Promise<Array<DocumentInterface>> {
//   const loader = new RecursiveUrlLoader("https://docs.smith.langchain.com/", {
//     maxDepth: 8,
//     timeout: 600,
//   });
//   return loader.load();
// }

// /**
//  * Load all of the LangChain.js API references via
//  * the `RecursiveUrlLoader` and return the documents.
//  * @returns {Promise<Array<DocumentInterface>>}
//  */
// async function loadAPIDocs(): Promise<Array<DocumentInterface>> {
//   const loader = new RecursiveUrlLoader(
//     "https://api.js.langchain.com/index.html/",
//     {
//       maxDepth: 8,
//       timeout: 600,
//     }
//   );
//   return loader.load();
// }

// /**
//  * Load all of the LangChain docs via the sitemap.
//  * @returns {Promise<Array<DocumentInterface>>}
//  */
// async function loadLangChainDocs(): Promise<Array<DocumentInterface>> {
//   const loader = new SitemapLoader("https://js.langchain.com/");
//   return loader.load();
// }

function getEmbeddingsModel() {
  return new OpenAIEmbeddings();
}

async function ingestDocs() {
  if (
    !process.env.POSTGRES_URL ||
    !process.env.POSTGRES_TABLE_NAME
  ) {
    throw new Error(
      "POSTGRES_URL, and POSTGRES_TABLE_NAME must be set in the environment"
    );
  }

  // const smithDocs = await loadLangSmithDocs();
  // console.debug(`Loaded ${smithDocs.length} docs from LangSmith`);
  // const apiDocs = await loadAPIDocs();
  // console.debug(`Loaded ${apiDocs.length} docs from API`);
  // const langchainDocs = await loadLangChainDocs();
  // console.debug(`Loaded ${langchainDocs.length} docs from documentation`);

  // if (!smithDocs.length || !apiDocs.length || !langchainDocs.length) {
  //   process.exit(1);
  // }

  // Step 1: Fetch and parse the sitemap
  const sitemapUrl = "https://docs.everydrone.io/sitemap.xml";  // or original source with placeholder
  const rawXml = await fetch(sitemapUrl).then((res) => res.text());

  const parser = new XMLParser();
  const sitemap = parser.parse(rawXml);

  // Step 2: Extract and fix URLs
  const rawUrls: string[] = sitemap.urlset.url.map((entry: any) => entry.loc);
  const urls = rawUrls
      .map((url) =>
          url.replace("your-docusaurus-site.example.com", "docs.everydrone.io"))
      .filter((val) => val.startsWith("https://docs.everydrone.io/docs/"));

  // Step 3: Load the docs using WebLoader and split them
  // Collect all Documents from all URLs together
  const allDocs: Document<Record<string, any>>[]  = [];

  for (const url of urls) {
    try {
      const cheerioLoader = new CheerioWebBaseLoader(url);
      const docs = await cheerioLoader.load();
      allDocs.push(...docs); // spread to flatten
    } catch (e) {
      console.error(`Failed to load ${url}:`, e);
    }
  }

  const textSplitter = new RecursiveCharacterTextSplitter({
    chunkOverlap: 200,
    chunkSize: 4000,
  });

  const docsTransformed = await textSplitter.splitDocuments(allDocs);

  // We try to return 'source' and 'title' metadata when querying vector store and
  // Weaviate will error at query time if one of the attributes is missing from a
  // retrieved document.

  for (const doc of docsTransformed) {
    if (!doc.metadata.source) {
      doc.metadata.source = "";
    }
    if (!doc.metadata.title) {
      doc.metadata.title = "";
    }
  }

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const pgClient = new Client({
    connectionString: process.env.PGVECTOR_DB_URL, // Set this in .env
  });
  await pgClient.connect();

  const embeddings = getEmbeddingsModel();
  const vectorStore = await PGVectorStore.initialize(embeddings, config);

  const connectionOptions = process.env.RECORD_MANAGER_DB_URL
    ? {
        connectionString: process.env.RECORD_MANAGER_DB_URL,
      }
    : {
        host: process.env.DATABASE_HOST,
        port: Number(process.env.DATABASE_PORT),
        user: process.env.DATABASE_USERNAME,
        password: process.env.DATABASE_PASSWORD,
        database: process.env.DATABASE_NAME,
      };

  const recordManager = new PostgresRecordManager(
    `postgres/${process.env.POSTGRES_TABLE_NAME}`,
    {
      postgresConnectionOptions: connectionOptions,
    }
  );
  await recordManager.createSchema();

  const indexingStats = await index({
    docsSource: docsTransformed,
    recordManager,
    vectorStore,
    cleanup: "full",
    sourceIdKey: "source",
    forceUpdate: process.env.FORCE_UPDATE === "true",
  });

  console.log(
    {
      indexingStats,
    },
    "Indexing stats"
  );

  try {
    const res = await pgClient.query(`SELECT COUNT(*) FROM ${process.env.PGVECTOR_TABLE_NAME}`);
    const numVecs = parseInt(res.rows[0].count, 10);
    console.log(`LangChain now has this many vectors: ${numVecs}`);
  } catch (e) {
    console.error(`Failed to fetch total vectors. ${e}`);
  }
}

ingestDocs().catch((e) => {
  console.error("Failed to ingest docs");
  console.error(e);
  process.exit(1);
});
