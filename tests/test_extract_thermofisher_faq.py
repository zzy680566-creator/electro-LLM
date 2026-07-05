import csv
import json
import shutil
import uuid
from pathlib import Path

import pytest

from tools.extract_thermofisher_faq import (
    build_thermofisher_search_url,
    classify_faq,
    extract_faq_detail,
    extract_doc_support_api_details,
    extract_rendered_product_faq_details,
    extract_search_results,
    faq_dedupe_key,
    make_chunk,
    run_extraction,
)


def make_test_root() -> Path:
    root = Path("data/raw/test/extract_thermofisher_faq") / uuid.uuid4().hex
    root.mkdir(parents=True)
    return root


def test_build_thermofisher_search_url_filters_to_product_faqs_by_default():
    url = build_thermofisher_search_url("电泳", page=28)

    assert "persona=DocSupport" in url
    assert "resultPage=28" in url
    assert "filter=document.result_type_s%3AProduct+FAQs" in url


def test_extract_search_results_finds_docsupport_links_and_snippets():
    html = """
    <html><body>
      <article class="result">
        <a href="/cn/zh/home/technical-resources/faqs/e-gel-smearing.html">
          E-Gel 电泳条带拖尾怎么办？
        </a>
        <p>样品盐浓度过高会导致分辨率低和拖尾。</p>
      </article>
      <article class="result">
        <a href="/cn/zh/home/shop/cart.html">购物车</a>
        <p>订购相关页面。</p>
      </article>
    </body></html>
    """

    results = extract_search_results(
        html,
        page_url="https://www.thermofisher.cn/search/results?query=%E7%94%B5%E6%B3%B3",
        query="电泳",
        result_page=2,
    )

    assert len(results) == 1
    assert results[0].faq_url == "https://www.thermofisher.cn/cn/zh/home/technical-resources/faqs/e-gel-smearing.html"
    assert results[0].title == "E-Gel 电泳条带拖尾怎么办？"
    assert "样品盐浓度过高" in results[0].snippet


def test_extract_rendered_product_faq_details_reads_expanded_answer_cards():
    html = """
    <html><body>
      <article class="search-result">
        <h3>小型凝胶电泳槽包括哪些组件？</h3>
        <a href="#">Answer</a>
        <div class="answer">小型凝胶电泳槽通常包括槽体、盖子、电极组件和制胶相关部件。</div>
        <span>Product FAQ</span>
      </article>
      <article class="search-result">
        <h3>电泳仪货号和报价是多少？</h3>
        <a href="#">Answer</a>
        <div class="answer">请联系销售获取价格和订购信息。</div>
        <span>Product FAQ</span>
      </article>
    </body></html>
    """

    details = extract_rendered_product_faq_details(
        html,
        page_url="https://www.thermofisher.cn/search/results?query=%E7%94%B5%E6%B3%B3",
        query="电泳",
        result_page=1,
    )

    assert len(details) == 2
    assert details[0].question == "小型凝胶电泳槽包括哪些组件？"
    assert "电极组件" in details[0].answer
    assert details[0].url.endswith("#product-faq-1")


def test_extract_doc_support_api_details_reads_product_faq_answers():
    payload = {
        "docSupportResults": [
            {
                "cardType": "FAQ",
                "label": "Product FAQ",
                "recordId": "FAQ_fc33",
                "question": "我在Tris-甘氨酸凝胶上进行蛋白质电泳，样品在凝胶底部停止电泳而标记物正常电泳。为什么会出现这种情况？",
                "answer": "<p>样品缓冲液离子强度过高会影响迁移。建议降低盐浓度并重新配制样品缓冲液。</p>",
                "answerId": "CN10607",
            },
            {
                "cardType": "SDS",
                "label": "SDS",
                "title": "not faq",
            },
        ]
    }

    details = extract_doc_support_api_details(
        payload,
        page_url="https://www.thermofisher.cn/search/results?query=%E7%94%B5%E6%B3%B3&persona=DocSupport",
        query="电泳",
        result_page=1,
    )

    assert len(details) == 1
    assert details[0].question.startswith("我在Tris-甘氨酸凝胶")
    assert details[0].answer == "样品缓冲液离子强度过高会影响迁移。建议降低盐浓度并重新配制样品缓冲液。"
    assert details[0].url.endswith("#CN10607")
    assert details[0].breadcrumbs == ["Product FAQ"]


def test_faq_dedupe_key_prefers_answer_id_over_paged_search_url():
    detail_page_1 = extract_faq_detail(
        "<html><body><h1>电泳为什么失败？</h1><p>检查缓冲液。</p></body></html>",
        url="https://www.thermofisher.cn/search/results?query=%E7%94%B5%E6%B3%B3&resultPage=1#CN10607",
        fallback_title="电泳为什么失败？",
        fallback_snippet="检查缓冲液。",
    )
    detail_page_2 = extract_faq_detail(
        "<html><body><h1>电泳为什么失败？</h1><p>检查缓冲液。</p></body></html>",
        url="https://www.thermofisher.cn/search/results?query=%E7%94%B5%E6%B3%B3&resultPage=2#CN10607",
        fallback_title="电泳为什么失败？",
        fallback_snippet="检查缓冲液。",
    )

    assert faq_dedupe_key(detail_page_1) == faq_dedupe_key(detail_page_2)


def test_extract_search_results_falls_back_to_json_encoded_links():
    html = """
    <html><body>
      <script>
        window.__SEARCH__ = {
          "url": "/cn/zh/home/technical-resources/faqs/northern-background.html",
          "title": "Northern 印迹背景高怎么办？",
          "description": "降低探针浓度并提高洗涤严格性。"
        };
      </script>
    </body></html>
    """

    results = extract_search_results(
        html,
        page_url="https://www.thermofisher.cn/search/results?query=%E7%94%B5%E6%B3%B3",
        query="电泳",
        result_page=1,
    )

    assert len(results) == 1
    assert results[0].faq_url.endswith("/cn/zh/home/technical-resources/faqs/northern-background.html")
    assert results[0].title == "Northern 印迹背景高怎么办？"


def test_extract_search_results_does_not_promote_navigation_links_from_global_page_text():
    html = """
    <html><body>
      <p>全站脚本和导航中多次出现电泳、条带、拖尾等词。</p>
      <a href="/cn/zh/home.html">Thermo Fisher Scientific Logo</a>
      <a href="/auth/initiate">登录</a>
    </body></html>
    """

    results = extract_search_results(
        html,
        page_url="https://www.thermofisher.cn/search/results?query=%E7%94%B5%E6%B3%B3",
        query="电泳",
        result_page=1,
    )

    assert results == []


def test_extract_search_results_ignores_general_search_container_links():
    html = """
    <html><body>
      <div class="general_search layout_cont_wrapper">
        <p>搜索词：电泳。页面导航还包含条带、拖尾等全局词。</p>
        <a href="/cn/zh/home/life-science/protein-biology.html">蛋白质生物学</a>
        <a href="/cn/zh/home/vertical-market-solutions/biopharma/antibody-therapy.html">
          加速抗体药物 从研发到商业化生产的全流程
        </a>
      </div>
    </body></html>
    """

    results = extract_search_results(
        html,
        page_url="https://www.thermofisher.cn/search/results?query=%E7%94%B5%E6%B3%B3",
        query="电泳",
        result_page=1,
    )

    assert results == []


def test_extract_faq_detail_ignores_script_text_inside_answer_container():
    html = """
    <html><body>
      <main class="main-content">
        <h1>E-Gel 电泳条带拖尾怎么办？</h1>
        <script>console.log('电泳 条带 拖尾 价格 订购');</script>
        <p>降低样品盐浓度并减少上样量。</p>
      </main>
    </body></html>
    """

    detail = extract_faq_detail(
        html,
        url="https://www.thermofisher.cn/cn/zh/home/technical-resources/faqs/e-gel.html",
        fallback_title="E-Gel 电泳条带拖尾怎么办？",
        fallback_snippet="降低样品盐浓度",
    )

    assert "console.log" not in detail.answer
    assert "订购" not in detail.answer
    assert "降低样品盐浓度" in detail.answer


def test_extract_faq_detail_reads_question_and_answer_from_static_html():
    html = """
    <html><body>
      <main>
        <h1>为什么琼脂糖凝胶电泳没有条带？</h1>
        <div class="faq-answer">
          <p>可能是上样量不足、染料失效或电泳方向错误。</p>
          <p>建议检查样品浓度、染料和电极方向。</p>
        </div>
      </main>
    </body></html>
    """

    detail = extract_faq_detail(
        html,
        url="https://www.thermofisher.cn/cn/zh/home/technical-resources/faqs/no-band.html",
        fallback_title="fallback",
        fallback_snippet="fallback snippet",
    )

    assert detail.question == "为什么琼脂糖凝胶电泳没有条带？"
    assert "上样量不足" in detail.answer
    assert "电极方向" in detail.answer


@pytest.mark.parametrize(
    ("question", "answer", "expected_label"),
    [
        (
            "E-Gel 电泳条带拖尾怎么办？",
            "样品盐浓度过高会导致分辨率低，建议降低盐浓度并减少上样量。",
            "keep",
        ),
        (
            "电泳仪货号和报价是多少？",
            "请咨询销售获取价格、库存、包装规格和订购信息。",
            "drop_product",
        ),
        (
            "PowerBase 红灯常亮是什么原因？",
            "检查胶盒与电极接触，确认凝胶平衡至室温后再运行。",
            "keep",
        ),
    ],
)
def test_classify_faq_keeps_experimental_troubleshooting_and_drops_commerce(question, answer, expected_label):
    detail = extract_faq_detail(
        f"<html><body><h1>{question}</h1><p>{answer}</p></body></html>",
        url="https://www.thermofisher.cn/cn/zh/home/technical-resources/faqs/example.html",
        fallback_title=question,
        fallback_snippet=answer,
    )

    classification = classify_faq(detail)

    assert classification.label == expected_label
    assert classification.score > 0
    assert classification.reasons


def test_classify_faq_reviews_missing_answers_instead_of_exporting_question_only_chunks():
    detail = extract_faq_detail(
        "<html><body><h1>电泳条带拖尾怎么办？</h1></body></html>",
        url="https://www.thermofisher.cn/search/results?query=%E7%94%B5%E6%B3%B3#CN00000",
        fallback_title="电泳条带拖尾怎么办？",
        fallback_snippet="",
    )

    classification = classify_faq(detail)

    assert classification.label == "review"
    assert "missing_answer" in classification.reasons


def test_classify_faq_drops_marketing_pages_even_when_body_mentions_workflow_terms():
    detail = extract_faq_detail(
        """
        <html><body>
          <h1>加速抗体药物 从研发到商业化生产的全流程</h1>
          <p>页面提到电泳、流式细胞仪、测序、流程和解决方案，但不是实验问题排查。</p>
        </body></html>
        """,
        url="https://www.thermofisher.cn/cn/zh/home/vertical-market-solutions/biopharma/antibody-therapy.html",
        fallback_title="加速抗体药物 从研发到商业化生产的全流程",
        fallback_snippet="",
    )

    classification = classify_faq(detail)

    assert classification.label == "drop_product"
    assert "marketing_or_category_url" in classification.reasons


def test_make_chunk_uses_vendor_faq_layer_metadata():
    detail = extract_faq_detail(
        """
        <html><body>
          <h1>Northern 印迹背景高怎么办？</h1>
          <p>降低探针浓度，提高杂交和洗涤严格性。</p>
        </body></html>
        """,
        url="https://www.thermofisher.cn/cn/zh/home/technical-resources/faqs/northern-bg.html",
        fallback_title="Northern 印迹背景高怎么办？",
        fallback_snippet="降低探针浓度",
    )
    classification = classify_faq(detail)

    chunk = make_chunk(detail, classification, index=1)

    assert chunk["source"] == "vendor_faq"
    assert chunk["metadata"]["knowledge_layer"] == "vendor_faq"
    assert chunk["metadata"]["filter_label"] == "keep"
    assert "Northern 印迹背景高怎么办？" in chunk["text"]


def test_run_extraction_writes_raw_review_and_filtered_chunks():
    root = make_test_root()
    try:
        search_html = root / "search.html"
        detail_keep = root / "e-gel-smear.html"
        detail_drop = root / "price.html"
        search_html.write_text(
            f"""
            <html><body>
              <article><a href="{detail_keep.resolve().as_uri()}">E-Gel 电泳条带拖尾怎么办？</a>
              <p>分辨率低和拖尾。</p></article>
              <article><a href="{detail_drop.resolve().as_uri()}">电泳仪货号和报价是多少？</a>
              <p>价格库存和订购。</p></article>
            </body></html>
            """,
            encoding="utf-8",
        )
        detail_keep.write_text(
            "<html><body><h1>E-Gel 电泳条带拖尾怎么办？</h1><p>降低盐浓度并减少上样量。</p></body></html>",
            encoding="utf-8",
        )
        detail_drop.write_text(
            "<html><body><h1>电泳仪货号和报价是多少？</h1><p>请咨询销售获取价格和库存。</p></body></html>",
            encoding="utf-8",
        )
        raw_out = root / "raw.jsonl"
        review_csv = root / "review.csv"
        chunks_out = root / "chunks.jsonl"

        stats = run_extraction(
            search_urls=[search_html.resolve().as_uri()],
            query="电泳",
            raw_out=raw_out,
            review_csv=review_csv,
            chunks_out=chunks_out,
            keep_labels={"keep"},
            timeout=5,
            user_agent="test-agent",
        )

        raw_rows = [json.loads(line) for line in raw_out.read_text(encoding="utf-8").splitlines()]
        chunk_rows = [json.loads(line) for line in chunks_out.read_text(encoding="utf-8").splitlines()]
        review_rows = list(csv.DictReader(review_csv.open(encoding="utf-8-sig")))

        assert stats["raw_records"] == 2
        assert stats["chunks"] == 1
        assert len(raw_rows) == 2
        assert len(review_rows) == 2
        assert {row["filter_label"] for row in review_rows} == {"keep", "drop_product"}
        assert chunk_rows[0]["metadata"]["filter_label"] == "keep"
        assert "条带拖尾" in chunk_rows[0]["text"]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_run_extraction_prefers_rendered_product_faq_cards_over_link_crawl():
    root = make_test_root()
    try:
        search_html = root / "rendered-search.html"
        search_html.write_text(
            """
            <html><body>
              <article class="search-result">
                <h3>E-Gel 电泳条带拖尾怎么办？</h3>
                <button>Answer</button>
                <div class="answer">降低样品盐浓度并减少上样量。</div>
                <span>Product FAQ</span>
              </article>
              <article class="search-result">
                <h3>电泳仪货号和报价是多少？</h3>
                <button>Answer</button>
                <div class="answer">请联系销售获取价格、库存和订购信息。</div>
                <span>Product FAQ</span>
              </article>
            </body></html>
            """,
            encoding="utf-8",
        )
        raw_out = root / "raw.jsonl"
        review_csv = root / "review.csv"
        chunks_out = root / "chunks.jsonl"

        stats = run_extraction(
            search_urls=[search_html.resolve().as_uri()],
            query="电泳",
            raw_out=raw_out,
            review_csv=review_csv,
            chunks_out=chunks_out,
            keep_labels={"keep"},
            timeout=5,
            user_agent="test-agent",
        )

        raw_rows = [json.loads(line) for line in raw_out.read_text(encoding="utf-8").splitlines()]
        chunk_rows = [json.loads(line) for line in chunks_out.read_text(encoding="utf-8").splitlines()]

        assert stats["raw_records"] == 2
        assert stats["chunks"] == 1
        assert {row["filter_label"] for row in raw_rows} == {"keep", "drop_product"}
        assert "降低样品盐浓度" in chunk_rows[0]["text"]
    finally:
        shutil.rmtree(root, ignore_errors=True)
