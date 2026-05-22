document.addEventListener('DOMContentLoaded', function() {
    var imageUpload = document.getElementById('image-upload');
    var processBtn = document.getElementById('process-btn');
    var uploadStatus = document.getElementById('upload-status');
    var currentImageFile = null;

    function setStatus(el, text, cls) {
        if (typeof el === 'string') el = document.getElementById(el);
        el.textContent = text;
        el.className = 'status-indicator ' + (cls || 'status-pending');
    }

    function showImg(id, phId, base64) {
        var img = document.getElementById(id);
        var ph = document.getElementById(phId);
        if (base64) {
            img.src = 'data:image/png;base64,' + base64;
            img.style.display = 'block';
            if (ph) ph.style.display = 'none';
        }
    }

    function hideAllImages() {
        var ids = ['vessel-pseudo-img','vessel-overlay-img',
                   'optic-pseudo-img','optic-overlay-img'];
        var phs = ['vessel-pseudo-ph','vessel-overlay-ph',
                   'optic-pseudo-ph','optic-overlay-ph'];
        ids.forEach(function(id) {
            var el = document.getElementById(id);
            if (el) { el.style.display = 'none'; el.src = ''; }
        });
        phs.forEach(function(id) {
            var el = document.getElementById(id);
            if (el) el.style.display = 'block';
        });
    }

    // Tab switching
    document.querySelectorAll('.tab-bar').forEach(function(bar) {
        bar.addEventListener('click', function(e) {
            if (!e.target.classList.contains('tab-btn')) return;
            var tabName = e.target.getAttribute('data-tab');
            bar.querySelectorAll('.tab-btn').forEach(function(b) { b.classList.remove('active'); });
            e.target.classList.add('active');
            var panel = bar.parentElement;
            panel.querySelectorAll('.tab-content').forEach(function(tc) { tc.classList.remove('active'); });
            var target = document.getElementById(tabName);
            if (target) target.classList.add('active');
        });
    });

    imageUpload.addEventListener('change', function(e) {
        var file = e.target.files[0];
        if (file) {
            currentImageFile = file;
            setStatus(uploadStatus, '已上传: ' + file.name + ' (' + formatFileSize(file.size) + ')', 'status-success');
            hideAllImages();
        }
    });

    processBtn.addEventListener('click', function() {
        if (!currentImageFile) { alert('请先上传眼底图像'); return; }
        processBtn.textContent = '处理中...';
        processBtn.disabled = true;
        setStatus(uploadStatus, '处理中: ' + currentImageFile.name, 'status-processing');
        setStatus('vessel-status', '正在处理血管分割...', 'status-processing');
        setStatus('optic-status', '正在处理视杯视盘分割...', 'status-processing');

        var formData = new FormData();
        formData.append('image', currentImageFile);

        fetch('/api/segment', { method: 'POST', body: formData })
        .then(function(r) { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
        .then(function(data) {
            if (data.error) throw new Error(data.error);
            setStatus(uploadStatus, '处理完成: ' + currentImageFile.name, 'status-success');
            setStatus('vessel-status', '血管分割完成', 'status-success');
            setStatus('optic-status', '视杯视盘分割完成', 'status-success');

            // Vessel results
            if (data.vessel) {
                showImg('vessel-pseudo-img', 'vessel-pseudo-ph', data.vessel.pseudo_color);
                showImg('vessel-overlay-img', 'vessel-overlay-ph', data.vessel.overlay);
            }

            // Optic results
            if (data.optic) {
                showImg('optic-pseudo-img', 'optic-pseudo-ph', data.optic.pseudo_color);
                showImg('optic-overlay-img', 'optic-overlay-ph', data.optic.overlay);
            }

            processBtn.textContent = '开始分割处理';
            processBtn.disabled = false;
        })
        .catch(function(err) {
            console.error(err);
            setStatus(uploadStatus, '处理失败: ' + err.message, 'status-error');
            setStatus('vessel-status', '处理失败', 'status-error');
            setStatus('optic-status', '处理失败', 'status-error');
            processBtn.textContent = '开始分割处理';
            processBtn.disabled = false;
            alert('处理失败: ' + err.message);
        });
    });

    // Export buttons
    document.getElementById('export-vessel-png').addEventListener('click', function() {
        exportCurrentTab('vessel');
    });
    document.getElementById('export-optic-png').addEventListener('click', function() {
        exportCurrentTab('optic');
    });

    function exportCurrentTab(type) {
        var activeTab = document.querySelector('#' + type + '-panel .tab-content.active img');
        if (activeTab && activeTab.src && activeTab.src.startsWith('data:image')) {
            var a = document.createElement('a');
            a.href = activeTab.src;
            a.download = type + '_segmentation.png';
            a.click();
        } else {
            alert('没有可导出的结果');
        }
    }

    function formatFileSize(bytes) {
        if (bytes < 1024) return bytes + ' B';
        if (bytes < 1024*1024) return (bytes/1024).toFixed(1) + ' KB';
        return (bytes/(1024*1024)).toFixed(1) + ' MB';
    }
});
